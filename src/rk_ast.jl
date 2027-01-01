# BRM-side `@rkppl` AST emission (phase 2 U3 retarget). Pure Julia: builds
# the `_RKEmittedProgram` (surface-spelling submodel `defs` + the `main`
# `begin ... end` block `Expr`). The extension captures the block with its
# local definitions before lowering. Emission has no RK dependency.
#
# Formula predictors: offset-only predictors emit a bare data
# affine (`mu = z`, no coefficients, no priors), and a predictor sharing
# its name with a data column is alpha-renamed (the single program
# namespace cannot hold both bindings). The AST is the sole emission
# path; the extension holds no fallback serializer.

# A macro head spelled bare, qualified by its module, or resolved to it.
_rk_source_macro(head, mod::Symbol, name::Symbol) = head === name ||
    (head isa GlobalRef && nameof(head.mod) === mod && head.name === name) ||
    isequal(head, Expr(:., mod, QuoteNode(name)))

# Explicit graph definitions keep their macro in the source and replay. A
# submodel is an @rkppl assignment definition, written bare or with its macro;
# `_rk_canonical_source_definition` spells it bare.
function _rk_source_definition(definition)
    definition = _brm_undoc(definition)
    kind = :rkppl
    body = definition
    if Meta.isexpr(definition, :macrocall)
        head = first(definition.args)
        kind = _rk_source_macro(head, :ReactiveKernels, Symbol("@kernel")) ? :kernel :
            _rk_source_macro(head, :ReactiveKernelsPPL, Symbol("@rkppl")) ? :rkppl :
            error("RK source: explicit definitions must use ReactiveKernels.@kernel " *
                "or ReactiveKernelsPPL.@rkppl")
        values = filter(arg -> !(arg isa LineNumberNode), definition.args[2:end])
        length(values) == 1 || error("RK source: explicit definition needs one named body")
        body = only(values)
        kind === :rkppl && !Meta.isexpr(body, :(=)) && error(
            "RK source: an @rkppl submodel is an assignment definition " *
            "`name(args...) = begin ... end`")
    elseif Meta.isexpr(definition, :function)
        kind = :function
    end
    body isa Expr && body.head in (:(=), :function) &&
        length(body.args) == 2 && Meta.isexpr(first(body.args), :call) ||
        error("RK source: definition must be an ordinary function, @rkppl or @kernel definition")
    name = first(first(body.args).args)
    name isa Symbol || error("RK source: definition requires a plain local callable name")
    (; name, kind)
end

# Extract the assignment or function from a validated source definition.
function _rk_definition_body(definition)
    definition = _brm_undoc(definition)
    Meta.isexpr(definition, :macrocall) || return definition
    only(filter(arg -> !(arg isa LineNumberNode), definition.args[2:end]))
end

# Emitted source spells a submodel as its bare assignment.
function _rk_canonical_source_definition(definition)
    if _brm_is_doc(definition)
        result = deepcopy(definition)
        result.args[4] = _rk_canonical_source_definition(definition.args[4])
        return result
    end
    Meta.isexpr(definition, :macrocall) &&
        _rk_source_definition(definition).kind === :rkppl || return definition
    _rk_definition_body(definition)
end

# Julia owns definition documentation, so the wrapper stays outside @rkppl.
# Native functions and @kernel definitions already carry their defining syntax.
function _rk_definition_expression(definition)
    if _brm_is_doc(definition)
        result = deepcopy(definition)
        result.args[4] = _rk_definition_expression(definition.args[4])
        return result
    end
    _rk_source_definition(definition).kind === :rkppl || return definition
    Expr(:macrocall, Symbol("@rkppl"), LineNumberNode(0),
        _rk_canonical_source_definition(definition))
end

# Attach records only within the lexical scope selected by the emitter. The
# optional mapping is supplied where names are chosen, never reconstructed
# from flattened private names. Component emitters call this before renaming
# their local declarations; plates supply their own enclosing authored path.
function _rk_documentation_block(block::Expr, documentation; path=(),
        names=Dict{Symbol,Symbol}())
    isempty(documentation) && return block
    by_target = Dict{Symbol,Vector{Tuple{Int,BRMDocumentation}}}()
    for (i, doc) in enumerate(documentation)
        length(doc.path) == length(path) + 1 &&
            doc.path[1:length(path)] == path || continue
        target = get(names, last(doc.path), last(doc.path))
        push!(get!(Vector{Tuple{Int,BRMDocumentation}}, by_target, target), (i, doc))
    end
    statements = map(block.args) do statement
        statement isa Expr || return statement
        _brm_is_doc(statement) && return statement
        lhs = _brm_statement_lhs(statement)
        targets = _brm_documentation_lhs(lhs)
        selected = _brm_documentation_records(by_target, targets)
        isempty(selected) ? statement : _brm_documented_statement(statement, selected)
    end
    Expr(block.head, statements...)
end

function _rk_documented_program(emitted::_RKEmittedProgram, documentation; kwargs...)
    isempty(documentation) && return emitted
    _rk_with_main(emitted, _rk_documentation_block(emitted.main, documentation; kwargs...))
end

# Source locations are not part of a definition's meaning, so two copies
# quoted at different sites still compare equal.
_rk_source_equal(a, b) = isequal(a, b)
function _rk_source_equal(a::Expr, b::Expr)
    a.head === b.head || return false
    xs = filter(arg -> !(arg isa LineNumberNode), a.args)
    ys = filter(arg -> !(arg isa LineNumberNode), b.args)
    length(xs) == length(ys) && all(splat(_rk_source_equal), zip(xs, ys))
end

# Several contributors (submodel hooks, callable providers) may each supply
# the one helper they share. A callable name owns one definition: an equal
# repeat is kept once, at its first position, so it still precedes every
# entry composing it; a different definition under the same name fails.
function _rk_unique_source_definitions(definitions)
    kept = Expr[]
    owners = Dict{Symbol,Expr}()
    for definition in definitions
        name = _rk_source_definition(definition).name
        previous = get(owners, name, nothing)
        if previous === nothing
            owners[name] = definition
            push!(kept, definition)
        elseif !_rk_source_equal(previous, definition)
            error("RK source: callable `$name` is defined more than once, " *
                "with different definitions")
        end
    end
    kept
end

function _rk_validate_source_definitions(emitted)
    bound = Set{Symbol}(first(binding) for binding in emitted.bindings)
    defined = Set{Symbol}()
    for definition in emitted.defs
        name = _rk_source_definition(definition).name
        name in defined && error("RK source: callable `$name` is defined more than once")
        push!(defined, name)
        name in bound && error(
            "RK source: callable `$name` is both bound and defined; use separate entry and leaf names")
    end
    nothing
end

# Assignments bind names throughout the helper's block, including across
# branches. A loop, let or lambda introduces a separate scope.
function _rk_helper_locals!(bound, x)
    if Meta.isexpr(x, (:block, :if, :elseif))
        foreach(arg -> _rk_helper_locals!(bound, arg), x.args)
    elseif Meta.isexpr(x, :(=), 2)
        _brm_bound_symbols!(bound, first(x.args))
    elseif Meta.isexpr(x, :local)
        for arg in x.args
            _brm_bound_symbols!(bound, Meta.isexpr(arg, :(=)) ? first(arg.args) : arg)
        end
    end
    bound
end

# Only free names can require another helper to be built first. Include
# callees and functions used as values, but never keyword or field labels.
function _rk_helper_reads!(used, x, bound=Set{Symbol}())
    if x isa Symbol
        x in bound || push!(used, x)
    elseif x isa Expr
        if Meta.isexpr(x, :generator)
            return _brm_generator_refs!(_rk_helper_reads!, used, x, bound)
        elseif Meta.isexpr(x, :->)
            inner = _brm_bound_symbols!(copy(bound), first(x.args))
            _rk_helper_reads!(used, first(x.args), inner) # type annotations
            return _rk_helper_reads!(used, last(x.args), inner)
        elseif Meta.isexpr(x, (:let, :for))
            bindings, body = x.args
            inner = copy(bound)
            for binding in (Meta.isexpr(bindings, :block) ? bindings.args : (bindings,))
                # Each initializer can read the previous bindings, and an
                # outer value of the name it is about to bind.
                if Meta.isexpr(binding, :(=), 2)
                    _rk_helper_reads!(used, last(binding.args), inner)
                    _brm_bound_symbols!(inner, first(binding.args))
                else
                    _brm_bound_symbols!(inner, binding)
                end
            end
            return _rk_helper_reads!(used, body, inner)
        elseif Meta.isexpr(x, :block)
            bound = _rk_helper_locals!(copy(bound), x)
        elseif Meta.isexpr(x, :kw)
            return _rk_helper_reads!(used, last(x.args), bound)
        end
        for arg in x.args
            value = x.head === :tuple && Meta.isexpr(arg, :(=)) ? last(arg.args) : arg
            _rk_helper_reads!(used, value, bound)
        end
    end
    used
end

# A parameter can shadow another definition. Its type and default still
# read the enclosing scope. In a keyword list, later defaults can also read
# earlier keywords, so work back from the body in reverse declaration order.
function _rk_parameter_reads!(read!, used, arg)
    if arg isa Symbol
        delete!(used, arg)
    elseif Meta.isexpr(arg, :parameters)
        for keyword in Iterators.reverse(arg.args)
            _rk_parameter_reads!(read!, used, keyword)
        end
    elseif Meta.isexpr(arg, :kw, 2) || Meta.isexpr(arg, :(::), 2)
        _rk_parameter_reads!(read!, used, first(arg.args))
        read!(used, last(arg.args))
    else
        read!(used, arg)
    end
end

# Visit only names this definition reads, in their original order. Hash
# iteration order must not affect either construction order or binding types.
function _rk_read_indices(positions, used)
    sort!(Int[positions[name] for name in used if haskey(positions, name)])
end

# A scoped edit can call helpers absent from the authored submodel. Only
# the names it reads affect captured definitions, never its fitted literals.
function _rk_law_reads(emitted)
    Dict(name => sort!(collect(_rk_source_symbols!(Set{Symbol}(), law.statements)))
        for (name, law) in emitted.laws)
end

# An ordinary helper can call a second function written below it. Construct
# the latter first, without changing source order in text or fitted records.
function _rk_definition_order(emitted, law_reads=_rk_law_reads(emitted))
    _rk_validate_source_definitions(emitted)
    definitions = map(emitted.defs) do def
        (; name, kind) = _rk_source_definition(def)
        signature, body = _rk_definition_body(def).args
        read! = kind === :function ? _rk_helper_reads! : _rk_source_symbols!
        used = read!(Set{Symbol}(), body)
        if kind === :rkppl && haskey(law_reads, name)
            union!(used, law_reads[name])
        end
        # Julia puts the keyword list before the positional arguments.
        for arg in signature.args[2:end]
            _rk_parameter_reads!(read!, used, arg)
        end
        (; name, kind, def, used)
    end
    positions = Dict(d.name => i for (i, d) in enumerate(definitions))
    order = empty(definitions)
    seen = Set{Symbol}()
    function visit(d)
        d.name in seen && return
        push!(seen, d.name)
        for i in _rk_read_indices(positions, d.used)
            visit(definitions[i])
        end
        push!(order, d)
    end
    for d in definitions
        d.kind === :rkppl || visit(d)
    end
    foreach(visit, definitions)
    order
end

# Names read by an emitted program. These depend only on its code; the values
# supplied for them always come from the current plan.
# `lengths` are the names read only as a plate's domain, `eachindex(name)`.
struct _RKSourceInputs
    computed::Set{Symbol}
    read::Set{Symbol}
    scalar_inputs::Set{Symbol}
    lengths::Set{Symbol}
end
function _RKSourceInputs(emitted::_RKEmittedProgram)
    computed = Set{Symbol}()
    for stmt in emitted.main.args
        _rk_source_assignments!(computed, stmt)
    end
    lengths, values = Set{Symbol}(), Set{Symbol}()
    for stmt in emitted.main.args
        domain = _rk_plate_length_source(stmt)
        domain === nothing || push!(lengths, domain)
        _rk_source_symbols!(values, domain === nothing ? stmt :
            last(last(_brm_undoc(stmt).args).args))
    end
    # A definition reads what it names beyond its own parameters: a column
    # that shares a parameter's name is not read by that.
    for definition in emitted.defs
        names = _rk_source_symbols!(Set{Symbol}(), definition)
        union!(values, setdiff!(names, _rk_definition_parts(definition).parameters))
    end
    read = _rk_source_symbols!(copy(values), emitted.main)
    declared = copy(computed)
    foreach(stmt -> _rk_source_outputs!(declared, stmt), emitted.main.args)
    _RKSourceInputs(computed, read, setdiff!(_rk_program_value_reads(emitted), declared),
        setdiff!(lengths, values))
end
# The name whose length is the domain of a `@plate for i in eachindex(name)`.
function _rk_plate_length_source(statement)
    statement = _brm_undoc(statement)
    Meta.isexpr(statement, :macrocall) && first(statement.args) === Symbol("@plate") &&
        Meta.isexpr(last(statement.args), :for) || return nothing
    range = first(last(statement.args).args)
    domain = Meta.isexpr(range, :(=), 2) ? last(range.args) : nothing
    Meta.isexpr(domain, :call, 2) && first(domain.args) === :eachindex &&
        last(domain.args) isa Symbol ? last(domain.args) : nothing
end
_rk_source_data_columns(plan, emitted::_RKEmittedProgram; frozen=nothing) =
    _rk_source_data_columns(plan, _RKSourceInputs(emitted); frozen)
Base.@nospecializeinfer _rk_source_data_columns(@nospecialize(rk::RKBRMI), emitted::_RKEmittedProgram) =
    _rk_source_data_columns(rk.plan, emitted;
        frozen=isnothing(rk.fitted) ? nothing : rk.fitted.frozen)

# Bind only source inputs. A column describing geometry must never shadow
# the emitted assignment that owns its executable value.
function _rk_source_data_columns(plan, source::_RKSourceInputs; frozen=nothing)
    (; computed, read) = source
    columns = Dict{Symbol,Any}()
    for (name, value) in plan.columns
        (name in computed || !(name in read)) && continue
        # A frozen fitted value supplies this read even on a prediction design
        # which omits the response column used to fit it.
        frozen !== nothing && haskey(frozen.inputs, name) && continue
        _rk_bind_source_column!(columns, name, value, plan, source.lengths)
    end
    for (name, value) in _rk_extent_bindings(plan)
        name in read || continue
        (name in computed || haskey(columns, name)) && error(
            "RK source: vector extent input `$name` collides with another binding")
        columns[name] = value
    end
    # Numeric scalars and whole predictor matrices bind by name. An input
    # must neither pin a declaration nor replace a frozen fit-role copy.
    for (name, value) in _rk_input_bindings(plan)
        frozen !== nothing && haskey(frozen.inputs, name) && continue
        name in source.scalar_inputs && !haskey(columns, name) && (columns[name] = value)
    end
    # A generated input may size a declaration, which no value read counts.
    for (name, value) in _rk_generated_inputs(plan)
        name in read && (columns[name] = value)
    end
    columns
end

# The numbers a plan can bind: the data's numeric scalars. The inputs the planner
# generates (`_rk_generated_inputs`) hold what no data field names: a literal
# `lkj_eta`, a known correlation's factor, a known scale, a factor's fitted
# levels and count.
_rk_input_bindings(_plan) = Dict{Symbol,Any}()
_rk_input_bindings(plan::_RKStructuralPlan) = plan.inputs
# Each generated input with the kind of value it holds: `:prior_constant` (a
# number a prior reads, `lkj_eta`, a known scale, a monotonic term's Dirichlet
# concentration), `:known_correlation` (the Cholesky factor of a known
# correlation), `:levels` (a factor's or monotonic term's fitted level table),
# `:level_count` or `:kernel_constant` (a Matérn `hsgp` term's smoothness, log
# constant and floor factor). `brm_descriptor(::RKBRMI)` reports the kind;
# everything else reads the values (`_rk_generated_inputs`).
const _RKGeneratedInput = @NamedTuple{kind::Symbol, value::Any}
_rk_generated_input_entries(_plan) = Dict{Symbol,_RKGeneratedInput}()
function _rk_generated_input_entries(plan::_RKStructuralPlan)
    inputs = Dict{Symbol,_RKGeneratedInput}(name => (; kind=:prior_constant, value=entry.value)
        for (name, entry) in plan.prior_reads)
    generate!(name, kind, value) = (inputs[name] = (; kind, value); nothing)
    for bucket in plan.ranef_buckets
        bucket.eta_input isa Symbol && !haskey(plan.inputs, bucket.eta_input) &&
            generate!(bucket.eta_input, :prior_constant, bucket.lkj_eta)
        bucket.known_input === nothing || generate!(bucket.known_input, :known_correlation,
            Matrix{Float64}(cholesky(Symmetric(bucket.known_cor)).L))
        for prior in bucket.sd_priors
            prior isa _BRMKnownScale && prior.input !== nothing &&
                generate!(prior.input, :prior_constant, prior.value)
        end
    end
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        foreach(value -> _rk_level_factor_input!(generate!, value), values(term.options))
        if term.kind in (:monotonic, :monotonic_summand)
            generate!(term.options.level_input, :levels, term.options.levels)
            generate!(term.options.alpha_input, :prior_constant, term.options.alpha)
            generate!(term.options.nincr_input, :level_count, length(term.options.alpha))
        end
        term.kind === :hsgp && haskey(term.options, :spectrum_input) &&
            generate!(term.options.spectrum_input, :kernel_constant, term.options.spectrum)
        term.kind === :factor && haskey(term.options, :level_input) || continue
        generate!(term.options.level_input, :levels, collect(term.options.index_levels))
        generate!(term.options.extent_input, :level_count, length(term.options.labels))
    end
    foreach(bucket -> _rk_level_factor_input!(generate!, bucket.level_cor), plan.ranef_buckets)
    inputs
end
_rk_generated_inputs(plan) = Dict{Symbol,Any}(name => entry.value
    for (name, entry) in _rk_generated_input_entries(plan))
# A known level correlation's factor, wherever a term holds it.
_rk_level_factor_name(lc) = Symbol("L_levelcor_", lc.name)
_rk_level_factor_input!(_generate!, _value) = nothing
function _rk_level_factor_input!(generate!, lc::_BRMLevelCorrelation)
    lc.kind === :data && generate!(_rk_level_factor_name(lc), :known_correlation, lc.factor)
    nothing
end
_rk_level_factor_input!(generate!, lc::_BRMMultigroupCorrelation) =
    _rk_level_factor_input!(generate!, lc.base)

_rk_extent_bindings(_plan) = ()
_rk_extent_bindings(plan::_RKStructuralPlan) = Iterators.flatten((
    (parameter.extent => parameter.size for parameter in plan.vector_parameters
        if parameter.extent !== nothing),
    # A declared matrix's data-computed extents.
    (extent.spelling => extent.value for parameter in plan.vector_parameters
        if parameter.spelled isa NamedTuple && haskey(parameter.spelled, :extents)
        for extent in parameter.spelled.extents if extent.spelling isa Symbol)))

# The numbers a column binds. BRM keeps a record table's cell axis and a
# member's codes as integer vectors that also carry where they came from. Planning and replay read that provenance from the plan and the
# model; a program reads the numbers alone, and RK's exporters take a package's
# array struct for the record of its fields (ReactiveKernels 0.2.51).
_rk_bound_column(value) = value
_rk_bound_column(axis::_BRMCollectionAxis) = axis.positions
_rk_bound_column(codes::_BRMMemberCodes) = codes.rows
# RKPPL binds numbers and arrays. A tuple is read by position, as a list is.
_rk_bound_column(value::Tuple) = collect(value)

_rk_bind_source_column!(columns, name, value, plan, _lengths) =
    (columns[name] = _rk_bound_column(value); columns)
_rk_bind_source_column!(_columns, name, ::NamedTuple, _plan, _lengths) =
    error("RKBRMI: the model reads the data field `$name`, a record, which RKBRMI cannot bind. " *
        "Give each part that the model reads as a data field of its own, or build the model " *
        "with SBBRMI.")
# A replay can leave a conditioned response unbound. An omitted response
# at fit time is unconditioned. Neither supplies a value for other inputs.
# A plate that takes only its length from the response's port needs no values:
# the new design says how many cells it has.
function _rk_bind_source_column!(columns, name, value::_BRMAbsentResponse, plan, lengths)
    value.omitted && return columns
    name in _rk_observed_names(plan) && return columns
    cells = name in lengths ? _brm_length_column(value) : nothing
    cells === nothing || return (columns[name] = cells; columns)
    error("RK reprocess: `new_data` omits response `$(value.name)`, which this " *
        "model also reads as `$name`; supply `$(value.name)`")
end

function _rk_source_assignments!(names, statement)
    statement isa Expr || return names
    if statement.head === :(=)
        _rk_source_lhs!(names, first(statement.args))
    elseif statement.head in (:macrocall, :for, :block)
        foreach(arg -> _rk_source_assignments!(names, arg), statement.args)
    end
    names
end

# Frozen labels are values, not source identifiers or categorical pool objects.
_rk_ast_level_value(value) = value
_rk_ast_level_value(value::CA.CategoricalValue) = _rk_ast_level_value(CA.unwrap(value))
_rk_ast_level_value(value::Symbol) = QuoteNode(value)
_rk_ast_level_values(values) = Expr(:vect, (_rk_ast_level_value(value) for value in values)...)

# The operands of `x[i...]` as RKPPL reads them. An index computed from the length of `x`, or
# from its size there, is written with the `end` of `x`: RKPPL takes a length for a column of
# positions. The range of a matrix's rows or columns is the range itself, `M[2:3, 1]`, and not
# a call of the function `:`. Through 0.3.213 the program held the length and that call, and
# the program of a saved fit still does (`_rk_checked_fitted_state`).
const _RK_COMPUTED_POSITIONS = gensym(:computed_positions)
_rk_computed_positions() = get(task_local_storage(), _RK_COMPUTED_POSITIONS, false)::Bool
function _rk_range end
function _rk_end_positions(@nospecialize(operands))
    _rk_computed_positions() && return operands
    object, n = first(operands), length(operands) - 1
    Any[object, (_rk_end_position(object, operands[d + 1], d, n) for d in 1:n)...]
end
_rk_end_position(_object, index, _d, _n) = index
function _rk_end_position(object::_BRMPreparedRef, index::_BRMPreparedExpr, d, n)
    f = index.callable
    _rk_is_last_index(f, index.args, arg -> arg isa _BRMPreparedRef && arg.name === object.name, d, n) &&
        return _BRMPreparedRef(:end, :scalar)
    f === getindex || f === (:) && n == 1 ? index : _BRMPreparedExpr(f === (:) ? _rk_range : f,
        map(arg -> _rk_end_position(object, arg, d, n), index.args), index.kwargs)
end
function _rk_end_position(object::NamedColumn, index::ExprColumn, d, n)
    f = getf(index)
    _rk_is_last_index(f, getargs(index), arg -> arg isa NamedColumn && name(arg) === name(object), d, n) &&
        return NamedColumn(:end, MissingColumn())
    f === getindex || f === (:) && n == 1 && return index
    args = map(arg -> _rk_end_position(object, arg, d, n), getargs(index))
    f === (:) ? ExprColumn(_rk_range, args...) : _brm_respelled(index, args...; getkwargs(index)...)
end
_rk_is_last_index(f, args, is_object, d, n) =
    f === length ? n == 1 && is_object(only(args)) :
    f === size && n > 1 && length(args) == 2 && is_object(first(args)) && last(args) === d

function _rk_lower_assignment_expr(node, name::Symbol)
    node isa Number && return node
    node isa AbstractVector{<:Real} && return Expr(:vect, node...)
    node isa _BRMPreparedRef && return node.name
    node isa _BRMPreparedExpr || error(
        "RK backend: internal: assignment `$name` holds an unlowerable node")
    isempty(node.kwargs) || error(
        "RK backend: internal: assignment `$name` carries keywords " *
        "(slice 1 admits pure positional calls)")
    operands = node.callable === getindex ? _rk_end_positions(node.args) : node.args
    lowered = map(operands) do arg
        _rk_lower_assignment_expr(arg, name)
    end
    node.callable === getindex && return Expr(:ref, lowered...)
    node.callable === _rk_range && return Expr(:call, :(:), lowered...)
    # A dotted call of an array and Julia's call of a whole one, as the value
    # route writes them (`_rk_value_expr!`).
    if node.callable isa _BRMBroadcastCall
        f = node.callable.f
        f === (-) && length(lowered) == 1 && return Expr(:call, :-, only(lowered))
        operator = get(_RK_DERIVED_BINOPS, f, get(_RK_DERIVED_CMP, f, nothing))
        isnothing(operator) || return Expr(:call, operator, lowered...)
        return Expr(:., get(_RK_DERIVED_MATH, f, _RKUnboundCallee(f)), Expr(:tuple, lowered...))
    elseif node.callable isa _BRMJuliaCall
        f = node.callable.f
        return Expr(:call, get(_RK_DERIVED_MATH, f, nameof(f)), lowered...)
    end
    # A call outside the names RK source spells (a prior argument's `eps()`)
    # keeps its callable; the emitted program binds it.
    head = node.callable in _RK_ASSIGNMENT_CALLABLES ? nameof(node.callable) :
        _RKUnboundCallee(node.callable)
    Expr(:call, head, lowered...)
end

function _rk_ast_coef_name(base::String, taken::Set{Symbol})
    name = Symbol(base)
    while name in taken
        name = Symbol(string(name), "_")
    end
    push!(taken, name)
    name
end

function _rk_ast_statistical_call!(definitions, taken, name, args...;
        kernel=false, template=getproperty(_BRM_STATISTICAL_VALUES, name),
        doc=get(_BRM_STATISTICAL_VALUE_DOCS, name, nothing))
    signature, body = template.args
    # Reuse a definition across distinct statistical blocks. A collision with
    # authored data, parameters or callable names only renames the definition.
    callee = _rk_ast_shared_definition!(definitions, taken, name,
        signature.args[2:end], deepcopy(body); kernel, head=template.head, doc)
    Expr(:call, callee, args...)
end

# A named indicator column of a shared factor's `position`-th coefficient
# level. Only variance-based shrinkage allocations read it; the effect itself
# gathers coefficients by level (`_rk_ast_affine`).
function _rk_ast_factor_indicator!(definitions, statements, taken, stem, term, position;
        column=only(term.columns))
    indicator = _rk_ast_fresh_name(string(stem, "_indicator"), taken)
    push!(statements, Expr(:(=), indicator,
        _rk_ast_statistical_call!(definitions, taken, :brm_factor_dummy, column,
            _rk_ast_level_value(term.options.level_values[position]); kernel=true)))
    indicator
end

# The fit-role twins a plan registered (`_rk_fit_twin!`), by twinned value.
function _rk_fit_sources(derived)
    sources = Dict{Symbol,Symbol}()
    for spec in derived
        twinned = _rk_fit_twinned(spec.label)
        twinned === nothing || (sources[twinned] = spec.name)
    end
    sources
end
function _rk_fit_twinned(label::Symbol)
    text = string(label)
    endswith(text, "#fit") ? Symbol(chop(text; tail=4)) : nothing
end
_rk_fit_of(fit_sources, value::Symbol) = get(fit_sources, value, value)
_rk_fit_of(_fit_sources, value) = value

# A horseshoe coefficient, as StanBlocks' `_sb_horseshoe`: the local scale
# and standardized draw, scaled by the predictor's shared global scale `tau`.
# Returns the call and the block's names for its two draws.
function _rk_ast_horseshoe_block!(definitions, taken, local_scale, tau, ratio)
    block = _rk_block_body()
    global_scale = _rk_block_argument!(block, :tau, tau)
    local_scale isa Symbol && (local_scale = _rk_block_argument!(block, :local_scale, local_scale))
    lambda, raw = _rk_block_local!(block, :lambda), _rk_block_local!(block, :raw)
    push!(block.statements, Expr(:call, :~, lambda, Expr(:call, :HalfCauchy, local_scale)),
        Expr(:call, :~, raw, Expr(:call, :Normal, 0, 1)))
    doc = @_rk_definition_doc """
        One horseshoe-shrunk coefficient.

        Draws the local scale `$lambda ~ HalfCauchy($local_scale)` and a standardized draw
        `$raw ~ Normal(0, 1)`, and returns `$raw * $lambda * $global_scale * $ratio`, where
        `$global_scale` is the predictor's shared global scale."""
    call = _rk_ast_block_call!(definitions, taken, "brm_horseshoe", block,
        Expr(:call, :*, raw, lambda, global_scale, ratio); doc)
    call, (; raw, lambda)
end

# A scalar `name ~ Horseshoe(...)`, as StanBlocks' `_sb_horseshoe_scaled`: the
# call's own global scale, local scale and standardized draw. Returns the call
# and the block's names for them (`raw`, `lambda`, `tau`).
function _rk_ast_scalar_horseshoe_block!(definitions, taken, local_scale, global_scale)
    block = _rk_block_body()
    local_scale isa Number ||
        (local_scale = _rk_block_argument!(block, :local_scale, local_scale))
    global_scale isa Number ||
        (global_scale = _rk_block_argument!(block, :global_scale, global_scale))
    raw, lambda, tau = _rk_block_local!(block, :raw), _rk_block_local!(block, :lambda),
        _rk_block_local!(block, :tau)
    push!(block.statements, Expr(:call, :~, raw, Expr(:call, :Normal, 0, 1)),
        Expr(:call, :~, lambda, Expr(:call, :HalfCauchy, local_scale)),
        Expr(:call, :~, tau, Expr(:call, :HalfCauchy, global_scale)))
    doc = @_rk_definition_doc """
        One horseshoe-shrunk scalar.

        Draws a standardized `$raw ~ Normal(0, 1)`, a local scale
        `$lambda ~ HalfCauchy($local_scale)` and its own global scale
        `$tau ~ HalfCauchy($global_scale)`, and returns `$raw * $lambda * $tau`."""
    call = _rk_ast_block_call!(definitions, taken, "brm_scalar_horseshoe", block,
        Expr(:call, :*, raw, lambda, tau); doc)
    call, (; raw, lambda, tau)
end

# A statistical block is one self-contained submodel, as in StanBlocks: it
# allocates its parameters with their priors and returns its post-processed
# value, so the caller writes one `lhs ~ block(...)` statement and the block's
# coordinates live under `lhs.`. Arguments are substituted by their caller
# expressions, so an argument must not shadow a caller name the body reads
# freely (`free`, e.g. a prior's hyperparameter), and a local must not
# capture a name from the free reads or from any argument's value.
struct _RKBlockBody
    free::Set{Symbol}
    captured::Set{Symbol}
    allocated::Set{Symbol}
    arguments::Vector{Symbol}
    values::Vector{Any}
    statements::Vector{Any}
end

function _rk_block_body(free...)
    names = _rk_source_symbols!(Set{Symbol}(), collect(Any, free))
    _RKBlockBody(names, copy(names), Set{Symbol}(), Symbol[], Any[], Any[])
end

function _rk_block_local!(block::_RKBlockBody, base)
    name = _rk_ast_fresh_name(string(base), union(block.captured, block.allocated))
    push!(block.allocated, name)
    name
end

function _rk_block_argument!(block::_RKBlockBody, base, value)
    symbols = _rk_source_symbols!(Set{Symbol}(), value)
    isempty(intersect(symbols, setdiff(block.allocated, block.arguments))) || error(
        "RK backend: internal: allocate block arguments before its locals")
    argument = _rk_ast_fresh_name(string(base), union(block.free, block.allocated))
    push!(block.allocated, argument)
    union!(block.captured, symbols)
    push!(block.arguments, argument)
    push!(block.values, value)
    argument
end

# Identical blocks share one definition. `doc` (`@_rk_definition_doc`)
# documents a new definition.
function _rk_ast_block_call!(definitions, taken, base, block::_RKBlockBody, value; doc=nothing)
    body = Expr(:block, block.statements..., Expr(:return, value))
    for definition in definitions
        definition = _brm_undoc(definition)
        Meta.isexpr(definition, :(=), 2) || continue
        call = first(definition.args)
        Meta.isexpr(call, :call) && isequal(call.args[2:end], block.arguments) &&
            isequal(last(definition.args), body) || continue
        return Expr(:call, first(call.args), block.values...)
    end
    name = _rk_ast_fresh_name(string(base), taken)
    push!(definitions, _rk_documented_definition(
        Expr(:(=), Expr(:call, name, block.arguments...), body), doc))
    Expr(:call, name, block.values...)
end

function _rk_ast_affine(predictor::_RKPredictorSpec, coefs::Dict{Int,Symbol},
        colref::Dict{Int}, refref::Dict{Int}; values::Bool=false,
        replacements=Dict{Int,Any}())
    summands = Any[]
    for (index, term) in enumerate(predictor.terms)
        if haskey(replacements, index)
            # A component value (or nothing, when an earlier one absorbed it).
            replacement = replacements[index]
            replacement === nothing || push!(summands, replacement)
        elseif term.kind === :intercept
            # A scalar; it broadcasts against the other (row-valued) summands.
            push!(summands, coefs[index])
        elseif term.kind === :continuous
            push!(summands, Expr(:call, :.*, coefs[index], colref[index]))
        elseif term.kind === :factor
            if haskey(term.options, :index)
                # Each row reads its level's coefficient; a treatment-coded
                # reference level reads the leading zero.
                coefficients = term.options.coding === :fullrank ? refref[index] :
                    Expr(:call, :vcat, 0.0, refref[index])
                push!(summands, Expr(:ref, coefficients, term.options.index))
                continue
            end
            # Factor use is always bare `c[g]`; the LevelMap (full cover
            # or subset) rides the broadcast prior, and unmapped rows
            # contribute 0.
            push!(summands, Expr(:ref, refref[index], colref[index]))
        elseif term.kind === :ranef_gather
            push!(summands, refref[index])
        elseif term.kind === :monotonic
            # The coefficient scales the explicitly computed cumulative weights.
            push!(summands, Expr(:call, :.*, coefs[index], refref[index]))
        elseif term.kind === :monotonic_summand
            # A coefficient-free cumulative-weight value.
            push!(summands, refref[index])
        elseif term.kind === :dar
            # A trajectory whose recurrence and axis are stated in the preamble.
            push!(summands, refref[index])
        elseif term.kind === :car
            # Each row's area effect, returned by the term's areal block.
            push!(summands, refref[index])
        elseif term.kind === :cdar
            # Each row's walk deviation, returned by the term's walk block.
            push!(summands, refref[index])
        elseif term.kind === :rw
            # Each row's walk value, returned by the term's walk block.
            push!(summands, refref[index])
        elseif term.kind === :offset
            push!(summands, colref[index])
        elseif term.kind === :structured
            push!(summands, refref[index])
        elseif term.kind === :spline
            # The ordinary fitted-basis product is a predictor summand.
            push!(summands, refref[index])
        elseif term.kind === :hsgp
            # The ordinary Hilbert basis/spectral product is a summand.
            push!(summands, refref[index])
        elseif term.kind === :gp || term.kind === :gmrf
            push!(summands, refref[index])
        elseif term.kind === :ar
            # Scaled scan summand: the thin layer classifies
            # `coef .* state` as a ScanSummandTerm (SB's `ar` latent
            # path with its free beta).
            push!(summands, Expr(:call, :.*, coefs[index], refref[index]))
        elseif term.kind === :me
            # Scaled latent summand: the thin layer classifies
            # `coef .* latent` as a ContinuousTerm over the plate
            # vector (SB's `me` true covariate with its free beta).
            push!(summands, Expr(:call, :.*, coefs[index], refref[index]))
        end
    end
    length(summands) == 1 ? only(summands) : Expr(:call, :.+, summands...)
end

# A predictor whose value is its lone intercept coefficient. It is emitted
# row-aligned (`fill`) and kept that way when any reader needs its rows.
function _rk_lone_intercept(predictor::_RKPredictorSpec, coefs::Dict{Int,Symbol}, affine)
    affine isa Symbol && predictor.row_source !== nothing || return false
    any(index -> predictor.terms[index].kind === :intercept &&
        get(coefs, index, nothing) === affine, eachindex(predictor.terms))
end

# A predictor whose every summand is row-less: its lone intercept and offsets
# of scalar model values (`mu ~ 0 + offset(theta)`, `mu ~ 1 + offset(theta)`).
# Like a lone intercept, it keeps its row source's rows.
function _rk_rowless_affine(predictor::_RKPredictorSpec, coefs::Dict{Int,Symbol}, affine)
    _rk_lone_intercept(predictor, coefs, affine) && return true
    predictor.row_source !== nothing &&
        any(_rk_scalar_model_offset, predictor.terms) || return false
    all(eachindex(predictor.terms)) do index
        term = predictor.terms[index]
        _rk_scalar_model_offset(term) || _rk_zero_width_factor(term) ||
            term.kind === :intercept && haskey(coefs, index)
    end
end

# Whether every occurrence of `name` in `value` is only broadcast: an operand
# of dotted calls and operators, never indexed (`getindex.`/`view.`) or passed
# whole to an ordinary call. An entry of a list `[1 .- w, w]` is read as the
# list is: the weights every row of a mixture shares (`Ref([1 .- w, w])`) take
# one number in each place, and one list of weights per row (`vcat.(1 .- w, w)`)
# needs the rows, without which it is one list the law would take apart.
function _rk_broadcasts(value, name::Symbol)
    value === name && return true
    value isa Expr || return true
    name in _rk_source_symbols!(Set{Symbol}(), value) || return true
    Meta.isexpr(value, :vect) && return all(arg -> _rk_broadcasts(arg, name), value.args)
    if value.head === :. && length(value.args) == 2 && Meta.isexpr(value.args[2], :tuple)
        f = first(value.args)
        f in (:getindex, :view) && return false
        name in _rk_source_symbols!(Set{Symbol}(), f) && return false
        args = value.args[2].args
        if f === :MixtureModel && length(args) == 2
            components, weights = args
            _rk_broadcasts(components, name) || return false
            shared = _rk_shared_weights(weights)
            return shared === nothing ?
                !(name in _rk_source_symbols!(Set{Symbol}(), weights)) :
                _rk_broadcasts(shared, name)
        end
        return all(arg -> _rk_broadcasts(arg, name), args)
    end
    if value.head === :call && first(value.args) isa Symbol
        op = string(first(value.args))
        startswith(op, ".") && length(op) > 1 &&
            return all(arg -> _rk_broadcasts(arg, name), value.args[2:end])
    end
    false
end

_rk_shared_weights(weights) =
    Meta.isexpr(weights, :call, 2) && first(weights.args) === :Ref ? last(weights.args) : nothing

# Whether `name` is read only by broadcasts in likelihood statements, or by
# broadcast definitions whose own values are read that way, as a link value
# (`sigma = exp.(log_sigma)`) is. A block-local read, a plain `~`, an indexing
# read or a whole-value call (an authored function, kernel input, design
# column or basis axis) needs its rows.
function _rk_broadcast_only(name::Symbol, statements, block_reads, seen=Set{Symbol}())
    name in block_reads && return false
    push!(seen, name)
    for statement in statements
        name in _rk_source_symbols!(Set{Symbol}(), statement) || continue
        if Meta.isexpr(statement, :call) && length(statement.args) == 3 &&
                first(statement.args) === :.~
            statement.args[2] === name && return false
            _rk_broadcasts(statement.args[3], name) || return false
        elseif Meta.isexpr(statement, :(=), 2) && first(statement.args) isa Symbol
            target, value = statement.args
            target === name && continue
            _rk_broadcasts(value, name) || return false
            target in seen ||
                _rk_broadcast_only(target, statements, block_reads, seen) || return false
        else
            return false
        end
    end
    true
end

# A lone intercept is its scalar coefficient when every reader only broadcasts
# it, so the observation plate shares the scalar instead of a filled row
# vector (rkppl-use §1). Readers are resolved on the finished program, after
# authored values and kernels are emitted. `lone` records each row-aligned
# predictor and its original affine expression. Read the current `fill`
# operand: callable binding resolution and scalar checks may have rewritten it.
function _rk_scalar_lone_intercepts(emitted::_RKEmittedProgram, lone::Dict{Symbol,Any})
    isempty(lone) && return emitted
    statements = emitted.main.args
    block_reads = reduce(union!, values(_rk_block_free_reads(emitted.defs));
        init=Set{Symbol}())
    scalar = Set(name for name in keys(lone)
        if _rk_broadcast_only(name, statements, block_reads))
    length(scalar) == length(lone) ||
        (statements = _rk_shared_weight_numbers(statements, setdiff(keys(lone), scalar)))
    isempty(scalar) && statements === emitted.main.args && return emitted
    main = Expr(:block, (Meta.isexpr(statement, :(=), 2) && first(statement.args) in scalar &&
            Meta.isexpr(last(statement.args), :call, 3) &&
            first(last(statement.args).args) === :fill ?
        Expr(:(=), first(statement.args), last(statement.args).args[2]) : statement
        for statement in statements)...)
    _rk_with_main(emitted, main)
end

# The weights every row of a mixture shares take one number in each place. A
# lone intercept that keeps its rows for another reader has the same number in
# all of them, so such a list reads the first: `Ref([1 .- w[1], w[1]])`.
function _rk_shared_weight_numbers(statements, filled)
    rows = Set{Symbol}(filled)
    lists = Set{Symbol}()
    for statement in statements
        if Meta.isexpr(statement, :(=), 2) && first(statement.args) isa Symbol
            _rk_first_row(last(statement.args), rows) === last(statement.args) ||
                push!(rows, first(statement.args))
        else
            _rk_map_shared_weights(statement) do weights
                weights isa Symbol && push!(lists, weights)
                weights
            end
        end
    end
    first_rows(list) = Meta.isexpr(list, :vect) ?
        Expr(:vect, map(entry -> _rk_first_row(entry, rows), list.args)...) : list
    changed = map(statements) do statement
        Meta.isexpr(statement, :(=), 2) && first(statement.args) in lists ?
            Expr(:(=), first(statement.args), first_rows(last(statement.args))) :
            _rk_map_shared_weights(first_rows, statement)
    end
    changed == statements ? statements : changed
end
# `value` with each row-aligned name it broadcasts read at its first row, or
# `value` itself when it broadcasts none.
function _rk_first_row(value, rows)
    value isa Symbol && return value in rows ? Expr(:ref, value, 1) : value
    value isa Expr || return value
    dotted = value.head === :. && length(value.args) == 2 && Meta.isexpr(value.args[2], :tuple)
    dotted && first(value.args) in (:getindex, :view) && return value
    args = dotted ? value.args[2].args :
        value.head === :call && first(value.args) isa Symbol &&
            startswith(string(first(value.args)), ".") ? value.args[2:end] : return value
    read = map(arg -> _rk_first_row(arg, rows), args)
    all(splat(===), zip(read, args)) && return value
    dotted ? Expr(:., first(value.args), Expr(:tuple, read...)) :
        Expr(:call, first(value.args), read...)
end
# `value` with `f` applied to the weights each `MixtureModel.(…, Ref(weights))` shares.
function _rk_map_shared_weights(f, value)
    value isa Expr || return value
    args = Any[_rk_map_shared_weights(f, arg) for arg in value.args]
    if value.head === :. && first(args) === :MixtureModel && length(last(args).args) == 2
        components, weights = last(args).args
        shared = _rk_shared_weights(weights)
        shared === nothing || (args[2] = Expr(:tuple, components, Expr(:call, :Ref, f(shared))))
    end
    Expr(value.head, args...)
end

# A value computed from a fit-role input alone (an indicator of one of its
# levels) is one further fitted values are computed from.
function _rk_ast_fitted_input!(fitted, name::Symbol, source)
    source isa Symbol && source in fitted.inputs && push!(fitted.inputs, name)
    name
end

# A column's variance an R2D2 budget allocates by, read off its fit-role twin:
# a fitted value of the program (`x_fit_var = brm_covariate_var(x_fit)`). A
# model-valued column (a covariate computed from parameters, a gathered latent
# field) has no twin: its variance over the predictor's rows is a named value
# of the program, computed per draw (`f_on_var = brm_covariate_var(f_on)`), as
# SBBRMI's `brm_col_variances` computes it.
function _rk_ast_fitted_variance!(definitions, statements, taken, fitted, column)
    call = _rk_ast_statistical_call!(definitions, taken, :brm_covariate_var, column;
        kernel=true)
    value = _rk_ast_fitted_value!(statements, taken, fitted, :brm_covariate_var, call)
    value === call || return value
    name = _rk_ast_fresh_name(string(column, "_var"), taken)
    push!(statements, Expr(:(=), name, call))
    name
end

# Each column's R2D2 scale `tau * sqrt(phi[share] * R2 / variance)`, with the
# column variances the caller emits (`_rk_ast_fitted_variance!`).
function _rk_ast_r2d2_scale(r2d2, addressee, variances; scalar=true)
    shares = r2d2.allocation[addressee]
    length(variances) == length(shares) || error(
        "RK backend: internal: R2D2 addressee `$addressee` has $(length(shares)) shares " *
        "but $(length(variances)) column variances")
    scales = Any[Expr(:call, :*, r2d2.tau,
        Expr(:call, :sqrt, Expr(:call, :/,
            Expr(:call, :*, Expr(:ref, r2d2.phi, shares[j]), r2d2.r2),
            variances[j]))) for j in eachindex(shares)]
    scalar ? only(scales) : Expr(:vect, scales...)
end

function _rk_ast_spline_ids(plan::_RKStructuralPlan)
    ids = Set{Symbol}()
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :spline || continue
        push!(ids, term.options.id)
    end
    ids
end

function _rk_ast_hsgp_ids(plan::_RKStructuralPlan)
    ids = Set{Symbol}()
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :hsgp || continue
        push!(ids, term.options.id)
    end
    ids
end

function _rk_ast_dotted(head::Symbol, args...)
    Expr(:., head, Expr(:tuple, args...))
end

# The `levels(g)[S]` subset literal dropping position `p` of `K`: edge
# drops spell as explicit literal ranges, middle drops as literal index
# lists (no `end` — the plan knows `K`, so the literal is exact).
function _rk_ast_subset_literal(p::Int, K::Int)
    p == 1 && return Expr(:call, :(:), 2, K)
    p == K && return Expr(:call, :(:), 1, K - 1)
    Expr(:vect, [1:p-1; p+1:K]...)
end

# A factor coefficient's broadcast prior: `c[levels(g)] .~ Fam.(...)`
# full-rank, `c[levels(g)[S]] .~ Fam.(...)` for a reference subset.
# Always stated (factors have no default prior); the scalar args
# broadcast over the LevelMap block. One family per block (the
# thin-layer wide-block rule); the plan family symbol is the head.
# A factor's fitted levels as the generated input holding them.
struct _RKLevelInput
    name::Symbol
end

function _rk_ast_factor_prior(coef::Symbol, col::Symbol,
        options::NamedTuple, K::Int, family::_RKPopulationFamily, args::Tuple)
    index = if haskey(options, :index)
        Expr(:call, :(:), 1, options.extent_input)
    elseif options.coding === :fullrank
        Expr(:call, :levels, col)
    else
        Expr(:ref, Expr(:call, :levels, col),
            _rk_ast_subset_literal(options.drop, K))
    end
    Expr(:call, :.~, Expr(:ref, coef, index),
        _rk_ast_population_broadcast(family, args...))
end

_rk_ast_response_uses_scale(family::Symbol) =
    family === :gaussian || family === :nb2_log ||
    family === :gamma_log || family === :beta_logit ||
    family === :beta_binomial_logit ||
    family === :student_t || family === :hurdle_poisson ||
    family === :wald || family === :von_mises ||
    family === :negative_binomial || family === :zero_inflated_poisson ||
    family === :lognormal || family === :weibull

# The scale-slot body spelling inside a bare response statement. A
# direct scale (outer name, literal, or the plan-forbidden nothing)
# passes through inline. A distributional scale predictor inverts its
# link on the predictor name exactly like a location predictor (`exp.`
# for log), so the response always reads the constrained vector.
function _rk_ast_response_scale(response::_RKLikelihoodSpec,
        rename::Dict{Symbol,Symbol}, predictor_link::Dict{Symbol,Symbol})
    name = response.scale_predictor
    name === nothing && return response.scale
    response.scale === nothing || error(
        "RK backend: internal: response `$(response.response)` carries " *
        "both a scalar scale and a scale predictor")
    actual = get(rename, name, name)
    link = predictor_link[name]
    link === :identity && return actual
    link === :log && return _rk_ast_dotted(:exp, actual)
    link === :logit && return _rk_ast_dotted(:logistic, actual)
    error("RK backend: internal: scale predictor `$name` has link `$link`")
end

# The Student-t degrees of freedom inside a bare response statement: a
# direct nu (outer name or literal) passes through inline, exactly one
# of the scalar/predictor pair set (the planner guarantees it). A
# modeled nu inverts its link on the predictor name exactly like a
# scale predictor (`exp.` for log), so the head always reads the
# constrained vector.
function _rk_ast_response_nu(response::_RKLikelihoodSpec,
        rename::Dict{Symbol,Symbol}, predictor_link::Dict{Symbol,Symbol})
    name = response.nu_predictor
    name === nothing || response.nu === nothing || error(
        "RK backend: internal: response `$(response.response)` carries " *
        "both a scalar nu and a nu predictor")
    name === nothing && return response.nu
    actual = get(rename, name, name)
    link = predictor_link[name]
    link === :identity && return actual
    link === :log && return _rk_ast_dotted(:exp, actual)
    link === :logit && return _rk_ast_dotted(:logistic, actual)
    error("RK backend: internal: nu predictor `$name` has link `$link`")
end

# The inverse-link spelling (`Bernoulli.(logistic.(η))`,
# `Poisson.(exp.(η))`, …) is what the `@rkppl` surface takes; the thin
# layer recovers the link-native HAVE from it — the lowered
# `LikelihoodSpec` carries the same family+link the link-faithful
# direct serializer produced, on all six slice-1 families (verified
# behaviorally against `lower_rkppl`, not assumed).
#
# `leaf` maps each role to its INLINE spelling: `:predictor` (the
# predictor name, possibly renamed), `:scale` (the scale value or
# link-inverted scale predictor), `:nu` (the Student-t degrees of
# freedom: the scalar value or the link-inverted nu predictor),
# `:zero_inflation` (the ZIP zero
# probability, literal or name, inline; a modeled-zi submodel rides
# `:scale` under `logistic.` instead), `:trials`/`:weights`/`:lower`/
# `:upper` (columns or literals inline),
# `:extra_predictors`/`:count_columns` (tail predictors / tail count
# columns inline). Evidence and weights STRUCTURE (which wrapper,
# whether weighted) still read from `response`.
#
# With `fused_heads`, the six families the thin layer desugars
# pre-spine (`BernoulliLogit.(eta)`, `PoissonLog.(eta)`,
# `BinomialLogit.(n, mu)`, `NegativeBinomial2Log.(eta, phi)`,
# `GammaLog.(alpha, eta)`, `BetaLogit.(mu, kappa)`) emit the fused
# spelling; the desugar rewrites each to exactly the decomposed twin
# below (same roles, same order), and evidence/weights wrappers
# recurse, so the lowered plan is identical by construction. Default
# on at the Digest-2 pin; `false` remains the decomposed-twin pin.
#

# A name not in `taken`, recorded there. The first collision appends `_`, later
# ones number the name (`x_2`, `x_3`, ...), as does every collision of a name
# that already ends in `_` (`y_1`): SBBRMI emits these names as Stan
# identifiers, and Stan reserves every identifier that ends in `__`.
function _rk_ast_fresh_name(base::String, taken::Set{Symbol})
    name = Symbol(base)
    stem = endswith(base, "_") ? base : string(base, "_")
    n = 0
    while name in taken
        n += 1
        name = n == 1 && stem != base ? Symbol(stem) : Symbol(stem, n)
    end
    push!(taken, name)
    name
end

function _rk_ast_response_dist(response::_RKLikelihoodSpec,
        leaf::Dict{Symbol,Any}, fused_heads::Bool,
        wrap_location::Bool=true)
    predictor = leaf[:predictor]
    # Mixture components reuse these branches per component: predictor
    # locations wrap (the decomposed twin — fused heads desugar
    # pre-spine on whole responses only, so components always spell
    # the wrapper form), while param/literal locations ride the
    # constrained scale bare. Single-family responses always wrap.
    base = if response.family === :gaussian
        _rk_ast_dotted(:Normal, predictor, leaf[:scale])
    elseif response.family === :bernoulli_logit
        # Triple 2 and triple 3 both lower to the T2 shape: the affine
        # value feeds logistic either way.
        fused_heads && wrap_location ?
            _rk_ast_dotted(:BernoulliLogit, predictor) :
            wrap_location ? _rk_ast_dotted(:Bernoulli,
                _rk_ast_dotted(:logistic, predictor)) :
            _rk_ast_dotted(:Bernoulli, predictor)
    elseif response.family === :poisson_log
        fused_heads && wrap_location ?
            _rk_ast_dotted(:PoissonLog, predictor) :
            wrap_location ? _rk_ast_dotted(:Poisson,
                _rk_ast_dotted(:exp, predictor)) :
            _rk_ast_dotted(:Poisson, predictor)
    elseif response.family === :binomial_logit
        # Both triples lower to one spelling: `Binomial.(n,
        # logistic.(p))` with a column or literal `n`.
        fused_heads && wrap_location ?
            _rk_ast_dotted(:BinomialLogit, leaf[:trials], predictor) :
            wrap_location ? _rk_ast_dotted(:Binomial, leaf[:trials],
                _rk_ast_dotted(:logistic, predictor)) :
            _rk_ast_dotted(:Binomial, leaf[:trials], predictor)
    elseif response.family === :bernoulli_probit
        _rk_ast_dotted(:Bernoulli,
            _rk_ast_dotted(:brm_invprobit, predictor))
    elseif response.family === :bernoulli_cloglog
        _rk_ast_dotted(:Bernoulli,
            _rk_ast_dotted(:brm_invcloglog, predictor))
    elseif response.family === :binomial_probit
        _rk_ast_dotted(:Binomial, leaf[:trials],
            _rk_ast_dotted(:brm_invprobit, predictor))
    elseif response.family === :binomial_cloglog
        _rk_ast_dotted(:Binomial, leaf[:trials],
            _rk_ast_dotted(:brm_invcloglog, predictor))
    elseif response.family === :beta_binomial_logit
        # Twin head (thin-layer decision, pair fam-betabinom): the
        # plan's `BetaBinomial2(n, mu, phi)` maps to
        # `BetaBinomial2.(n, logistic.(mu), phi)` (hurdle precedent);
        # precision rides the scale slot, scalars inline bare. No
        # fused head: one spelling either way.
        wrap_location ? _rk_ast_dotted(:BetaBinomial2, leaf[:trials],
            _rk_ast_dotted(:logistic, predictor),
            leaf[:scale]) :
        _rk_ast_dotted(:BetaBinomial2, leaf[:trials], predictor,
            leaf[:scale])
    elseif response.family === :beta_logit
        # Mean-concentration form: the plan pins mu (the predictor
        # itself) and kappa identical in both positions, so the same
        # values emit twice. `probit`/`cloglog` are thin-layer link
        # words (peel-and-discard, like `logistic`/`exp`); the AST
        # never calls them.
        mu = wrap_location ? _rk_ast_dotted(:logistic, predictor) : predictor
        kappa = leaf[:scale]
        fused_heads && wrap_location ?
            _rk_ast_dotted(:BetaLogit, predictor, kappa) :
            _rk_ast_dotted(:Beta,
                Expr(:call, :.*, mu, kappa),
                Expr(:call, :.*, Expr(:call, :.-, 1, mu), kappa))
    elseif response.family === :nb2_log
        fused_heads && wrap_location ?
            _rk_ast_dotted(:NegativeBinomial2Log, predictor, leaf[:scale]) :
            wrap_location ? _rk_ast_dotted(:NegativeBinomial2,
                _rk_ast_dotted(:exp, predictor),
                leaf[:scale]) :
            _rk_ast_dotted(:NegativeBinomial2, predictor, leaf[:scale])
    elseif response.family === :hurdle_poisson
        # Twin head (thin-layer decision, pair fam-hurdle): the plan's
        # `HurdlePoisson(lambda, p_zero)` maps to
        # `HurdlePoisson.(exp.(eta), p_zero)` (NB2 precedent); the hu
        # submodel rides the scale slot under `logistic.`, scalars
        # inline bare. No fused head: one spelling either way.
        wrap_location ? _rk_ast_dotted(:HurdlePoisson,
            _rk_ast_dotted(:exp, predictor),
            leaf[:scale]) :
        _rk_ast_dotted(:HurdlePoisson, predictor, leaf[:scale])
    elseif response.family === :wald
        # Twin head (thin-layer decision, pair fam-inversegaussian):
        # the plan's `InverseGaussian(mu, lam)` maps to
        # `InverseGaussian.(exp.(eta), lam)` (NB2 precedent); scalars
        # inline bare. No fused head: one spelling either way.
        wrap_location ? _rk_ast_dotted(:InverseGaussian,
            _rk_ast_dotted(:exp, predictor),
            leaf[:scale]) :
        _rk_ast_dotted(:InverseGaussian, predictor, leaf[:scale])
    elseif response.family === :negative_binomial
        # Twin head (thin-layer decision, pair fam-nb1): the plan's
        # `NegativeBinomial(r, p)` maps to
        # `NegativeBinomial.(exp.(eta), p)` (NB2 precedent); the
        # modeled-p submodel rides the scale slot under `logistic.`
        # (pair nuisance-nb1p), scalars inline bare. No fused head:
        # one spelling either way.
        wrap_location ? _rk_ast_dotted(:NegativeBinomial,
            _rk_ast_dotted(:exp, predictor),
            leaf[:scale]) :
        _rk_ast_dotted(:NegativeBinomial, predictor, leaf[:scale])
    elseif response.family === :weibull
        # Twin head (thin-layer decision, pair fam-weibull): the
        # plan's `Weibull(k, theta)` maps to
        # `Weibull.(k, exp.(eta))` (Distributions `(shape, scale)`
        # order, NB2 precedent); scalars inline bare. No fused
        # head: one spelling either way.
        wrap_location ? _rk_ast_dotted(:Weibull,
            leaf[:scale],
            _rk_ast_dotted(:exp, predictor)) :
        _rk_ast_dotted(:Weibull, leaf[:scale], predictor)
    elseif response.family === :exponential_log
        # Twin head (thin-layer decision, pair fam-exp): the plan's
        # `Exponential(mu)` maps to `Exponential.(exp.(eta))`
        # (Poisson-shaped single-arg twin); no scale slot. No fused
        # head: one spelling either way.
        wrap_location ? _rk_ast_dotted(:Exponential,
            _rk_ast_dotted(:exp, predictor)) :
        _rk_ast_dotted(:Exponential, predictor)
    elseif response.family === :gamma_log
        # Mean-shape form: the plan pins both alpha positions identical,
        # so the same value emits twice.
        shape = leaf[:scale]
        loc = wrap_location ? _rk_ast_dotted(:exp, predictor) : predictor
        fused_heads && wrap_location ?
            _rk_ast_dotted(:GammaLog, shape, predictor) :
            _rk_ast_dotted(:Gamma, shape, Expr(:call, :./, loc, shape))
    elseif response.family === :student_t
        # Dedicated single head (thin-layer decision, pair fam-student):
        # the plan's `LocationScale(mu, s, TDist(nu))` maps to
        # `StudentT.(nu, mu, sigma)` by arg reorder (Stan
        # `student_t(nu, mu, sigma)` order), the same class of
        # normalization as the existing spelling maps. A modeled nu
        # rides under `exp.` (the scale-predictor precedent). No
        # `LocationScale` twin: the Normal single-head precedent
        # governs (no link wrap to bridge).
        _rk_ast_dotted(:StudentT, leaf[:nu], predictor, leaf[:scale])
    elseif response.family === :zero_inflated_poisson
        # Dedicated single head (thin-layer decision, pair fam-zip):
        # the plan's `ZeroInflatedPoisson(lambda, zi)` maps to
        # `ZeroInflatedPoisson.(exp.(lambda), zi)` (Julia/Stan
        # `(lambda, zi)` order); a modeled `logit(zi)` submodel rides
        # the scale slot under `logistic.` instead (the hurdle hu
        # precedent). No fused head and no decomposed twin: one
        # spelling either way, so the fused flag changes nothing.
        zi = response.scale_predictor === nothing ?
            leaf[:zero_inflation] : leaf[:scale]
        _rk_ast_dotted(:ZeroInflatedPoisson,
            _rk_ast_dotted(:exp, predictor), zi)
    elseif response.family === :von_mises
        # Twin heads (thin-layer decision, pair fam-vonmises): exact
        # `VonMises(mu, kappa)` maps to `VonMises.(mu, kappa)` and
        # `CircularVonMises` appends the literal principal interval
        # (Distributions `(mu, kappa)` order + `(lo, hi)`). kappa
        # rides the scale slot (scalars inline bare, the `log(kappa)`
        # submodel under `exp.`). No fused head: one spelling either
        # way.
        interval = response.interval
        interval === nothing ?
            _rk_ast_dotted(:VonMises, predictor, leaf[:scale]) :
            _rk_ast_dotted(:CircularVonMises, predictor, leaf[:scale],
                interval[1], interval[2])
    elseif response.family === :lognormal
        # Single head (thin-layer decision, pair fam-lognormal): the
        # plan's `LogNormal(mu, sigma)` maps to
        # `LogNormal.(mu, sigma)` (Distributions `(mu, sigma)`
        # order); sigma rides the scale slot (scalars inline bare, the
        # `log(sigma)` submodel under `exp.`). No fused head: one
        # spelling either way.
        _rk_ast_dotted(:LogNormal, predictor, leaf[:scale])
    elseif response.family === :categorical_logit && response.class_rows
        # A class block: row i holds observation i's K−1 non-reference logits,
        # class 1 the zero reference; K is the bound level table's.
        _rk_ast_dotted(:CategoricalLogit, Expr(:call, :eachrow, predictor))
    elseif response.family === :categorical_logit
        # Reference-coded: K−1 non-reference etas, class 1 the implicit
        # zero reference (class order follows predictor order).
        _rk_ast_dotted(:CategoricalLogit, predictor,
            leaf[:extra_predictors]...)
    elseif response.family === :ordered_logit
        # The cutpoint statement owns its ordered coordinates.
        _rk_ast_dotted(:OrderedLogistic, predictor, Expr(:call, :Ref, response.thresholds))
    elseif response.family === :ordinal
        # Thresholds, discrimination and category-specific effects are values
        # declared in this same source block.
        structure = response.ordinal_structure === :cumulative ?
            :Cumulative : :StoppingRatio
        linktag = response.link === :logit ? :LogitLink :
            response.link === :probit ? :ProbitLink : :CloglogLink
        _rk_ast_dotted(:Ordinal, Expr(:call, structure),
            Expr(:call, linktag), predictor,
            Expr(:call, :Ref, response.thresholds), leaf[:discrimination],
            (haskey(leaf, :threshold_effects) ? (leaf[:threshold_effects],) : ())...)
    elseif response.family === :multinomial
        # Lead count column (LHS) + trials + simplex + tail count columns.
        _rk_ast_dotted(:Multinomial, leaf[:trials], Expr(:call, :Ref, predictor))
    elseif response.family === :categorical
        Expr(:call, :Categorical, predictor)
    elseif response.family === :mixture
        _rk_ast_mixture_dist(response, leaf)
    end
    evidence = response.evidence
    dist = _rk_ast_response_modifier(base, evidence.kind,
        get(leaf, :lower, -Inf), get(leaf, :upper, Inf))
    response.weights isa Symbol ?
        _rk_ast_dotted(:weighted, dist, leaf[:weights]) : dist
end

function _rk_ast_response_modifier(base, kind, lower, upper)
    kind === :none && return base
    kind in (:truncated, :censored) && return _rk_ast_dotted(kind, base, lower, upper)
    kind === :interval_censored && return _rk_ast_dotted(kind, base, upper)
    # A coarsened Ordinal row: the response is its range's open lower end.
    kind === :coarsened && return _rk_ast_dotted(:interval_censored, base, upper)
    error("RK backend: unsupported response evidence `$kind`")
end

# The class count behind a leveled response: the planned `n_levels`
# when set, else the tail/count arity implies it (K−2 tails, K−1 tail
# counts). A mismatch is an internal error.
function _rk_ast_response_levels(response::_RKLikelihoodSpec)
    family = response.family
    # A class block carries its class count in its bound level table.
    response.class_rows && return response.n_levels
    implied = family === :categorical_logit ?
        length(response.extra_predictors) + 2 :
        length(response.count_columns) + 1
    n = response.n_levels
    n === nothing && return implied
    n == implied || error(
        "RK backend: internal: response `$(response.response)` plans " *
        "$n levels but carries $implied")
    n
end

# One mixture component's inline spelling: a synthesized single-family
# spec (the dist branches read family/evidence/weights from the spec —
# evidence/weights are always none here — and every role from the leaf,
# so the spec's own predictor slot is unread) plus that leaf plus the
# wrap flag (predictor locations wrap, params/literals ride bare).
function _rk_ast_mixture_leaves(response::_RKLikelihoodSpec,
        rename::Dict{Symbol,Symbol}, predictor_link::Dict{Symbol,Symbol})
    map(response.mixture_components) do comp
        wrap = comp.location_kind === :predictor
        loc = wrap ? get(rename, comp.location::Symbol, comp.location) :
            comp.location
        cspec = _RKLikelihoodSpec(comp.family, comp.link, response.response,
            response.response, comp.scale, comp.scale_predictor, nothing,
            _RKResponseEvidence(:none, nothing, nothing), response.label,
            response.trials, nothing, nothing, Symbol[], Symbol[], nothing,
            nothing, Symbol[], nothing, Symbol[], nothing,
            _RKMixtureComponent[], nothing, nothing, nothing, nothing,
            nothing)
        cleaf = Dict{Symbol,Any}(:predictor => loc)
        if _rk_ast_response_uses_scale(comp.family)
            cleaf[:scale] =
                _rk_ast_response_scale(cspec, rename, predictor_link)
        end
        comp.family === :binomial_logit &&
            (cleaf[:trials] = response.trials)
        (cspec, cleaf, wrap)
    end
end

# A finite mixture over the planned components: each component emits
# its decomposed twin (fused heads desugar pre-spine on whole
# responses only — components always spell the wrapper form), with
# predictor locations link-wrapped and param/literal locations bare.
# Literal weights inline; a Dirichlet simplex name rides bare; the
# complementary weights of one scalar spell `[1 - w, w]` (or `[w, 1 - w]`).
_rk_ast_mixture_weights(weights::Vector) = Expr(:vect, weights...)
_rk_ast_mixture_weights(weights::Symbol) = weights
function _rk_ast_mixture_weights(weights::_RKMixtureComplement)
    w = weights.parameter
    complement = Expr(:call, :-, 1, w)
    weights.complement_first ? Expr(:vect, complement, w) : Expr(:vect, w, complement)
end
_rk_ast_mixture_weights(::Nothing) =
    error("RK backend: internal: mixture has no planned weights")

function _rk_ast_mixture_dist(response::_RKLikelihoodSpec,
        leaf::Dict{Symbol,Any})
    comp_exprs = map(leaf[:mixture]) do (cspec, cleaf, wrap)
        _rk_ast_response_dist(cspec, cleaf, false, wrap)
    end
    weights_expr = _rk_ast_mixture_weights(response.mixture_weights)
    _rk_ast_dotted(:MixtureModel, _rk_ast_dotted(:vcat, comp_exprs...),
        Expr(:call, :Ref, weights_expr))
end

# Build the bare response statement for a response: `resp .~ dist`
# with every role spelled inline (predictor and scale-predictor names
# renamed like any other use-site). This is exactly the statement a
# one-shot stream submodel would expand to (the old `*_glm` shells took
# a precomputed predictor while borrowing Stan/SB's fused
# design-matrix-plus-coefficients name, so they were renamed out of
# existence); emitting it directly keeps the lowered program identical
# while the surface stays honest. Missing evidence sides pass ∓Inf
# floats; the thin layer normalizes them back to nothing at bind.
function _rk_ast_response_stmt(response::_RKLikelihoodSpec,
        rename::Dict{Symbol,Symbol}, predictor_link::Dict{Symbol,Symbol},
        fused_heads::Bool, threshold_effects_name=nothing)
    family = response.family
    leaf = Dict{Symbol,Any}(
        :predictor => get(rename, response.predictor, response.predictor))
    if _rk_ast_response_uses_scale(family)
        leaf[:scale] =
            _rk_ast_response_scale(response, rename, predictor_link)
    end
    if family === :student_t
        # Scalar or modeled (sampled/assignment names pass through;
        # only predictor names alpha-rename and invert their link).
        response.nu === nothing && response.nu_predictor === nothing &&
            error("RK backend: internal: response `$(response.response)` " *
                  "plans Student-t without degrees of freedom")
        leaf[:nu] = _rk_ast_response_nu(response, rename, predictor_link)
    end
    if family === :zero_inflated_poisson
        # Scalar-only (sampled/assignment names pass through; only
        # predictor names alpha-rename) — except a modeled-zi
        # submodel, which rides the scale slot (`leaf[:scale]`)
        # instead and leaves this `nothing`.
        response.zero_inflation === nothing &&
            response.scale_predictor === nothing && error(
            "RK backend: internal: response `$(response.response)` plans " *
            "zero-inflated Poisson without a zero probability")
        leaf[:zero_inflation] = response.zero_inflation
    end
    if family === :binomial_logit || family === :binomial_probit ||
            family === :binomial_cloglog || family === :beta_binomial_logit ||
            family === :multinomial
        leaf[:trials] = response.trials
    end
    if response.weights isa _RKPrecisionWeights
        leaf[:scale] = Expr(:call, :./, leaf[:scale],
            _rk_ast_dotted(:sqrt, response.weights.source))
    elseif response.weights isa Symbol
        leaf[:weights] = response.weights
    end
    kind = response.evidence.kind
    if kind === :truncated || kind === :censored
        lower = response.evidence.lower
        upper = response.evidence.upper
        leaf[:lower] = lower === nothing ? -Inf : lower
        leaf[:upper] = upper === nothing ? Inf : upper
    elseif kind === :interval_censored || kind === :coarsened
        leaf[:upper] = response.evidence.upper
    end
    if family === :categorical_logit
        _rk_ast_response_levels(response)
        leaf[:extra_predictors] =
            Any[get(rename, p, p) for p in response.extra_predictors]
    elseif family === :multinomial
        _rk_ast_response_levels(response)
        leaf[:count_columns] = response.count_columns
    elseif family === :mixture
        leaf[:mixture] =
            _rk_ast_mixture_leaves(response, rename, predictor_link)
    end
    if family === :ordinal
        d = response.discrimination
        leaf[:discrimination] = d === nothing ? 1.0 :
            d isa Symbol && haskey(predictor_link, d) ?
            _rk_ast_dotted(:exp, get(rename, d, d)) : d
        if response.threshold_coefs !== nothing
            leaf[:threshold_effects] = Expr(:call, :eachrow, threshold_effects_name)
        end
    end
    lhs = response.response
    if family === :multinomial
        lhs = Expr(:call, :eachrow, Expr(:call, :hcat, lhs, response.count_columns...))
    end
    Expr(:call, :.~, lhs,
        _rk_ast_response_dist(response, leaf, fused_heads))
end

# Count columns are graph values, so a row likelihood cannot require them to
# arrive as precomputed bound data. A numerical plate computes normalized
# pointwise scores; the ordinary scoring adapter reads those scores unchanged.
function _rk_ast_multinomial_response_stmt!(definitions, statements, taken,
        response, rename)
    response.evidence.kind === :none || error(
        "RK backend: multinomial count rows do not support response evidence modifiers")
    columns = Expr(:tuple, response.response, response.count_columns...)
    probabilities = get(rename, response.predictor, response.predictor)
    scores = _rk_ast_fresh_name(string(response.response, "_multinomial_scores"), taken)
    cell = first(_rk_ast_statistical_call!(definitions, taken, :brm_multinomial_cell).args)
    expression = _rk_ast_statistical_call!(definitions, taken, :brm_multinomial_scores,
        cell, columns, response.trials, probabilities; kernel=true)
    response.weights === nothing || (expression = Expr(:call, :.*, expression, response.weights))
    push!(statements, Expr(:(=), scores, expression))
    reader = _rk_ast_fresh_name("brm_logdensity_value", taken)
    push!(definitions, _rk_documented_definition(:(function $reader(observed, logdensity)
        return logdensity
    end), @_rk_definition_doc("""
        The log density of an observation whose score is computed beforehand: returns
        `logdensity` (a row's multinomial log probability) for the `LogDensity` law.""")))
    Expr(:call, :.~, response.response, _rk_ast_dotted(:LogDensity, reader, scores))
end

# SBBRMI's `<target>`: a linked predictor's carries its link (`log_v`).
_rk_ast_linked_target(predictor) = predictor.link === :identity ?
    string(predictor.name) : string(predictor.link, "_", predictor.name)
# Whether the predictor is one smooth term drawn under the predictor's own
# link-scale name `name` (`_rk_smooth_term_id!`).
_rk_ast_sole_smooth(predictor, name::Symbol) = any(term ->
    term.kind in (:hsgp, :spline) && term.options.id === name, predictor.terms)

# Each linked predictor's linear predictor, by the name its responses read it
# under: `log_v` of `log(v) ~ …`, whose authored name is the response-scale
# value `v = exp.(log_v)`. A reader of link-scale values reads these.
function _rk_link_scale_names(emitted::_RKEmittedProgram, predictors)
    linked = Set(p.name for p in predictors if p.link !== :identity)
    names = Dict{Symbol,Symbol}()
    isempty(linked) && return names
    for entry in emitted.main.args
        statement = _brm_undoc(entry)
        Meta.isexpr(statement, :(=), 2) && first(statement.args) in linked || continue
        value = last(statement.args)
        Meta.isexpr(value, :., 2) && Meta.isexpr(value.args[2], :tuple, 1) || continue
        names[first(statement.args)] = only(value.args[2].args)
    end
    names
end

# A monotonic component is named as SBBRMI names its carrier: the first
# `mo(c)` is `mo_c`, and a repeat of the column, in another predictor or
# twice in one, is `mo_<target>_c` with a serial if needed. `mo1` likewise.
function _rk_ast_monotonic_name(term, predictor, taken)
    head = term.kind === :monotonic_summand ? "mo1" : "mo"
    name = Symbol(head, "_", term.options.source)
    stem = string(head, "_", _rk_ast_linked_target(predictor), "_", term.options.source)
    serial = 1
    while name in taken
        name = serial == 1 ? Symbol(stem) : Symbol(stem, "_", serial)
        serial += 1
    end
    push!(taken, name)
    name
end

# Repeated monotonic terms over one index column with one configuration (head,
# coefficient or not) are one joint block: `mo_<c>` owns a simplex column, with
# that predictor's Dirichlet concentration, and a coefficient when the term has
# one, per predictor, and returns the levels × predictors table of effects. Each
# predictor gathers its column as `mo_<target>_<c>` (user decision `1pj2p5j`). A
# configuration used once keeps its own component, named by
# `_rk_ast_monotonic_name`.
function _rk_ast_monotonic_groups(plan, vector_priors, hs_priors, taken)
    keyed = Dict{Any,Vector{Any}}()
    keys_in_order = Any[]
    for predictor in _brm_statements(plan.predictors), (index, term) in enumerate(predictor.terms)
        term.kind in (:monotonic, :monotonic_summand) || continue
        head = term.kind === :monotonic_summand ? :mo1 : :mo
        effect = head === :mo && !haskey(hs_priors, (predictor.name, term.addressee))
        nincr = length(only(vector_priors[term.options.increments].args))
        key = (head, effect, only(term.columns), nincr)
        haskey(keyed, key) || (keyed[key] = Any[]; push!(keys_in_order, key))
        push!(keyed[key], (predictor, index, term))
    end
    members = Dict{Tuple{Symbol,Int},Any}()
    groups = Any[]
    for key in keys_in_order
        occurrences = keyed[key]
        length(occurrences) > 1 || continue
        head, effect, column, _ = key
        source = last(first(occurrences)).options.source
        group = (; block=_rk_ast_fresh_name(string(head, "_", source), taken),
            head, effect, column, source, entries=Any[])
        push!(groups, group)
        for (j, (predictor, index, _)) in enumerate(occurrences)
            name = _rk_ast_fresh_name(string(head, "_",
                _rk_ast_linked_target(predictor), "_", source), taken)
            members[(predictor.name, index)] = (; group, column=j, name)
        end
    end
    (; members, groups)
end

# Each joint block's call goes before its first column read; its predictors'
# coefficients and simplexes are recorded per column for coordinate transport.
function _rk_ast_emit_joint_monotonic!(definitions, statements, groups, taken, coordinates)
    for group in groups
        entries = sort(group.entries; by=e -> e.column)
        priors = [entry.prior for entry in entries]
        call, betas = _rk_ast_joint_monotonic_component!(definitions, taken,
            group.block, [entry.alpha for entry in entries], priors;
            spelled=[entry.alpha_input for entry in entries],
            nincr=first(entries).nincr_input)
        first_read = findfirst(s -> any(e -> s === e.read, entries), statements)
        insert!(statements, first_read, call)
        for (entry, beta) in zip(entries, betas)
            _rk_coordinate_record!(coordinates, (; kind=:monotonic,
                declaration=group.block, column=entry.column, predictor=entry.predictor,
                head=group.head, source=group.source, beta=entry.beta && beta !== nothing,
                beta_declaration=beta === nothing ? nothing : first(beta),
                beta_index=beta === nothing ? () : last(beta)))
            _rk_start_term_record!(coordinates, entry.predictor, entry.start_term,
                group.block, (; simplex=:simplex_incr); column=entry.column)
        end
    end
    statements
end

# Varying-name pre-pass (uniform split form): one `b_<suffix>` draws
# component per bucket (SBBRMI's name) plus one `ranef_<target>_<suffix>`
# per slice. The `ranef_` prefix cannot collide with the thin layer's
# implicit `r_<target>_<group>` term labels; `taken` dedups the rest.
# Rename-independent (targets use original predictor names), so names
# pre-mint before predictor emission.
function _rk_ast_ranef_names!(
        plan::_RKStructuralPlan, taken::Set{Symbol})
    draws = Dict{Int,Symbol}()
    effects = Dict{Tuple{Symbol,Symbol,Union{Symbol,Nothing}},Symbol}()
    for (bi, bucket) in enumerate(plan.ranef_buckets)
        suffix = bucket.id === nothing ? string(bucket.group) :
            string(bucket.id, "_", bucket.group)
        draws[bi] = _rk_ast_coef_name(
            "b_" * suffix * (bucket.completes === nothing ? "" : "_rest"), taken)
        for (target, _) in bucket.slices
            effect = _rk_ast_coef_name(
                "ranef_" * string(target) * "_" * suffix, taken)
            effects[(target, bucket.group, bucket.id)] = effect
        end
    end
    draws, effects
end

# A term hyperparameter's law in its block: the sampled parameter's prior, the
# value its address holds it at (`length_scale(lp, gp(x)) = value`), or the
# expression over model values its address sets it to
# (`sd(lp, gp(x)) = sqrt(log1pexp(s))`).
_rk_ast_param_law(parameter::_RKSampledParameter, _bindings=nothing, _taken=nothing) =
    last(_rk_ast_sampled(parameter).args)
_rk_ast_param_law(known::_BRMKnownTermValue, _bindings=nothing, _taken=nothing) = known.value
_rk_ast_param_law(derived::_BRMDerivedTermValue, bindings, taken) =
    _rk_ast_derived_law(_rk_value_expr!(bindings, _brm_prepare_expr(derived.expression), taken))

# A derived hyperparameter's law is its value expression under a head of its
# own: walkers see the model values it reads, and its block statement assigns
# it rather than drawing it.
_rk_ast_derived_law(value) = Expr(:brm_derived_term_value, value)
_rk_ast_is_derived_law(law) = Meta.isexpr(law, :brm_derived_term_value, 1)

# A term hyperparameter's block statement: `name ~ law`, or `name = value` for a
# known value, which is a constant of the block rather than a parameter, and
# for a derived one, a value of the block.
_rk_ast_hyper_statement(name, law::Real) = Expr(:(=), name, law)
_rk_ast_hyper_statement(name, law) = _rk_ast_is_derived_law(law) ?
    Expr(:(=), name, only(law.args)) : Expr(:call, :~, name, law)

# The operands of an emitted value expression, without call heads: a call's
# or keyword's head, and a dotted call's callee (`exp.(a)`, `Expr(:., :exp,
# Expr(:tuple, :a))`), are emitted callable bindings, not values it reads.
function _rk_ast_value_operands(value::Expr)
    value.head in (:call, :kw) && return (2, value.args[2:end])
    Meta.isexpr(value, :., 2) && Meta.isexpr(value.args[2], :tuple) &&
        return (2, value.args[2:2])
    (1, value.args)
end
# `value` with each operand passed through `f`, call heads unchanged.
function _rk_ast_map_operands(f, value::Expr)
    first_operand, _ = _rk_ast_value_operands(value)
    Expr(value.head, value.args[1:first_operand-1]...,
        map(f, value.args[first_operand:end])...)
end

# The model values a derived law reads enter its block as arguments, so a
# block local of the same name cannot capture them (as `_rk_ast_component_prior_inputs`
# does for a component).
function _rk_block_derived_inputs!(block, laws...)
    replacements = Dict{Symbol,Symbol}()
    function collect!(value)
        if value isa Symbol
            haskey(replacements, value) ||
                (replacements[value] = _rk_block_argument!(block, :prior_input, value))
        elseif value isa Expr
            foreach(collect!, last(_rk_ast_value_operands(value)))
        end
    end
    function rename(value)
        value isa Symbol && return get(replacements, value, value)
        value isa Expr ? _rk_ast_map_operands(rename, value) : value
    end
    map(laws) do law
        _rk_ast_is_derived_law(law) || return law
        collect!(only(law.args))
        _rk_ast_derived_law(rename(only(law.args)))
    end
end

function _rk_ast_sampled(parameter::_RKSampledParameter)
    name = parameter.name
    family, override = parameter.family, parameter.support_override
    if override === :positive
        head = family === :Cauchy ? :HalfCauchy : :HalfNormal
        return Expr(:call, :~, name,
            Expr(:call, head, parameter.args[2]))
    end
    if override === :interval
        # Unit-interval truncated-Normal (dar persistence): the thin-layer
        # screen takes `truncated(Normal(mu, s), 0, 1)` exactly.
        return Expr(:call, :~, name,
            Expr(:call, :truncated,
                Expr(:call, :Normal,
                    parameter.args[1], parameter.args[2]),
                0, 1))
    end
    if override isa Tuple && first(override) in (:truncated, :restricted)
        # Explicit normalized truncation and declaration-only support bounds
        # use different ordinary source forms, preserving absolute densities.
        wrapper, lower, upper = override
        return Expr(:call, :~, name,
            Expr(:call, wrapper,
                Expr(:call, family, parameter.args...),
                lower, upper))
    end
    family === :Flat && return Expr(:call, :~, name, Expr(:call, :Flat))
    # A `family_by` law is declared with its support (`_rk_ast_family_by!`),
    # which only a parameter's own declaration emits.
    family === :family_by && error(
        "RK backend: `$name ~ family_by(…)` is a parameter's own prior; a term's " *
        "hyperparameter cannot take one")
    family === :LKJCovarianceFactor && error(
        "RK backend: covariance factors require explicit scale and LKJ statements")
    family === :Horseshoe && error(
        "RK backend: `$name ~ Horseshoe(…)` is a parameter's own block; a term's " *
        "hyperparameter cannot take one")
    Expr(:call, :~, name, Expr(:call, family, parameter.args...))
end

# Each constrained or unconstrained vector carries its own explicit prior.
function _rk_ast_vector_parameter(parameter::_RKVectorParameter)
    if parameter.family === :ordered_normal
        return Expr(:call, :~, parameter.name, Expr(:call, :Ordered,
            Expr(:call, :Normal, parameter.args...), _rk_threshold_extent(parameter)))
    elseif parameter.family === :vector_normal
        return Expr(:call, :.~, Expr(:ref, parameter.name,
            Expr(:call, :(:), 1, _rk_threshold_extent(parameter))),
            _rk_ast_dotted(:Normal, parameter.args...))
    elseif parameter.family === :elementwise
        # A declared vector: its element's scalar law, broadcast.
        law = last(_rk_ast_sampled(only(parameter.args)).args)
        extent = parameter.extent === nothing ? parameter.size :
            parameter.extent
        return Expr(:call, :.~, Expr(:ref, parameter.name,
            Expr(:call, :(:), 1, extent)), _rk_ast_broadcast_law(law))
    elseif parameter.family === :mvnormal
        return Expr(:call, :~, Expr(:ref, parameter.name,
            Expr(:call, :(:), 1, something(parameter.extent, parameter.size))),
            Expr(:call, :MvNormal, parameter.args...))
    end
    if parameter.family in (:matrix_elementwise, :matrix_rows_dirichlet,
            :matrix_cols_dirichlet)
        rows, cols = parameter.spelled.extents
        array = Expr(:ref, parameter.name, Expr(:call, :(:), 1, rows.spelling),
            Expr(:call, :(:), 1, cols.spelling))
        parameter.family === :matrix_elementwise && return Expr(:call, :.~, array,
            _rk_ast_broadcast_law(last(_rk_ast_sampled(only(parameter.args)).args)))
        slices = parameter.family === :matrix_rows_dirichlet ? :eachrow : :eachcol
        return Expr(:call, :.~, Expr(:call, slices, array),
            Expr(:call, :Dirichlet, parameter.spelled.dirichlet...))
    end
    parameter.family === :simplex_dirichlet || return nothing
    alpha = only(parameter.args)
    Expr(:call, :~, parameter.name,
        Expr(:call, :Dirichlet, something(parameter.spelled, Expr(:vect, alpha...))))
end

# `restricted(Normal(a, b), lo, hi)` -> `restricted.(Normal.(a, b), lo, hi)`:
# a scalar law broadcast over a declared vector, its wrapped base law too.
function _rk_ast_broadcast_law(law::Expr)
    Meta.isexpr(law, :call) || return law
    head, args = law.args[1], law.args[2:end]
    head in (:restricted, :truncated) && !isempty(args) &&
        (args = [_rk_ast_broadcast_law(first(args)); args[2:end]])
    Expr(:., head, Expr(:tuple, args...))
end

# A `@plate` block: `name[i] ~ Normal(loc, scale)` over the range
# column's index (length `n_obs`, like every column). GP latents take
# the standardized default; `me` latents take the shared-scalar args.
# The macrocall carries a synthetic line node; the surface reads only
# `args[3]`.
function _rk_ast_plate(name::Symbol, range::Symbol,
        loc::Float64=0.0, scale::Float64=1.0)
    cell = Expr(:call, :~,
        Expr(:ref, name, :i), Expr(:call, :Normal, loc, scale))
    loop = Expr(:for, Expr(:(=), :i, Expr(:call, :eachindex, range)),
        Expr(:block, cell))
    Expr(:macrocall, Symbol("@plate"), LineNumberNode(0), loop)
end

function _rk_ast_gp_pair_calls(node, callee)
    node isa Expr || return node
    args = map(arg -> _rk_ast_gp_pair_calls(arg, callee), node.args)
    Meta.isexpr(node, :call) && first(args) === :gp_pair_locations &&
        (args[1] = callee)
    Expr(node.head, args...)
end

function _rk_ast_gp_covariance!(definitions, taken, axes, sigma, rho, period, jitter;
        periodic=false, iso=true)
    templates = StatisticalPreparation._GP_FORMULA_COVARIANCE_MODELS
    pair = _rk_ast_statistical_call!(definitions, taken,
        :brm_gp_pair_locations, :x; kernel=true,
        template=templates.gp_pair_locations, doc=@_rk_definition_doc("""
            The location pairs of a GP covariance over the axis `x`: returns
            `(left, right, row, col)`, the locations as a column and as a row and their
            indices, which a covariance plate pairs elementwise."""))
    template = periodic ? templates.gp_periodic_cov :
        StatisticalPreparation._gp_exp_quad_cov_model(length(axes), iso; guarded=false)
    template = _rk_ast_gp_pair_calls(template, first(pair.args))
    args = periodic ? (only(axes), sigma, rho, period, jitter) : (axes..., sigma, rho, jitter)
    doc = periodic ? @_rk_definition_doc("""
            The periodic GP covariance matrix over the axis `x`:
            `sigma^2 * exp(-2 * sin(pi * abs(xi - xj) / period)^2 / rho^2)`, plus `jitter` on the
            diagonal.""") : @_rk_definition_doc("""
            The exponentiated-quadratic GP covariance matrix over the axes: `sigma^2` times
            `exp(-sum((xi - xj)^2 / (2 * rho^2)))` over the axes$(iso ? "" :
                ", with one length scale `rho[j]` per axis"), plus `jitter` on the diagonal.""")
    _rk_ast_statistical_call!(definitions, taken,
        periodic ? :brm_gp_periodic_cov : :brm_gp_exp_quad_cov, args...;
        kernel=true, template, doc)
end

# An exact GP, as StanBlocks' `_sb_gp`/`_sb_gp_aniso`/`_sb_gp_periodic`: the length-scale
# and marginal-scale priors with standardized innovations, returning the
# Cholesky-scaled latent draw at each location. The covariance arguments are
# (axes..., sigma, rho, period, jitter); `period` is 0 for exp_quad.
function _rk_ast_gp_block!(definitions, taken, term; bindings=Pair{Symbol,Any}[])
    options = term.options
    rho_prior = _rk_ast_param_law(options.rho_param, bindings, taken)
    sigma_prior = _rk_ast_param_law(options.sigma_param, bindings, taken)
    block = _rk_block_body(rho_prior, sigma_prior)
    axes = [_rk_block_argument!(block, length(term.columns) == 1 ? :x : Symbol(:x_, j), column)
        for (j, column) in enumerate(term.columns)]
    rho_prior, sigma_prior = _rk_block_derived_inputs!(block, rho_prior, sigma_prior)
    rho, sigma = _rk_block_local!(block, :rho), _rk_block_local!(block, :sigma)
    axis, z = _rk_block_local!(block, :axis), _rk_block_local!(block, :z)
    rho_statement = if options.iso
        _rk_ast_hyper_statement(rho, rho_prior)
    elseif options.rho_param isa _BRMKnownTermValue
        values = rho_prior isa Real ? fill(rho_prior, length(axes)) : rho_prior
        Expr(:(=), rho, Expr(:vect, values...))
    elseif options.rho_param isa _BRMDerivedTermValue
        # One expression sets every axis's length scale.
        Expr(:(=), rho, Expr(:vect, fill(only(rho_prior.args), length(axes))...))
    else
        Expr(:call, :.~, Expr(:ref, rho, Expr(:call, :(:), 1, length(axes))),
            _rk_ast_broadcast_law(rho_prior))
    end
    push!(block.statements, rho_statement,
        _rk_ast_hyper_statement(sigma, sigma_prior),
        Expr(:(=), axis, Expr(:call, :eachindex, first(axes))),
        Expr(:call, :.~, Expr(:ref, z, axis), _rk_ast_dotted(:Normal, 0, 1)))
    covariance = _rk_ast_gp_covariance!(definitions, taken, axes, sigma, rho,
        options.cov === :periodic ? options.period : 0.0, options.jitter;
        periodic=options.cov === :periodic, iso=options.iso)
    # Without a factor, a covariance of known values has none at any point.
    latent = options.rho_param isa _BRMKnownTermValue &&
        options.sigma_param isa _BRMKnownTermValue ? :brm_known_gp_latent : :brm_gp_latent
    scales = options.iso ? "the length scale `$rho`" :
        "a length scale per axis, `$rho[1:$(length(axes))]`,"
    doc = @_rk_definition_doc """
        An exact Gaussian process over the input axes $(join(("`$a`" for a in axes), ", ")).

        Draws $scales the marginal scale `$sigma` and standardized innovations
        `$z[eachindex($(first(axes)))] ~ Normal(0, 1)`, and returns the latent value at each
        location, `$latent(covariance, $z)`: the $(options.cov === :periodic ? "periodic" :
            "exponentiated-quadratic") covariance's Cholesky factor times `$z`."""
    _rk_ast_block_call!(definitions, taken, "brm_gp", block,
        Expr(:call, latent, covariance, z); doc), (; length_scale=rho, sigma), (z,)
end

function _rk_ast_gp_names(plan::_RKStructuralPlan)
    names = Set{Symbol}()
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :gp || continue
        options = term.options
        push!(names, options.rho, options.sigma, options.z, options.f)
    end
    names
end

# The coordinates RKPPL gives the sampled steps of a non-centered `@scan`, by
# the first array it carries (RKPPL `_scan_innovation_name`).
_rk_scan_draws(state) = Symbol(:_ppl_scan_z_, state)

# An AR(1) latent path, as StanBlocks' `_sb_ar1`: the sampled
# `phi_raw ~ Normal(0, 1)`, the `phi = tanh(phi_raw)` stationarity map and the
# non-centered `@scan` recurrence that reads it, returning the path. The map
# stands above the recurrence: a model's code reads a name its earlier
# statements define (RKPPL 0.2). The loop bound
# is the authored term's explicit data-axis length; the seed + innovation
# shape is SB's `ar1_recurse` verbatim (`u[1] = eps[1]`,
# `u[t] = phi*u[t-1] + eps[t]`).
function _rk_ast_ar_block!(definitions, taken, nsteps)
    block = _rk_block_body()
    T = _rk_block_argument!(block, :T, nsteps)
    phi_raw, phi = _rk_block_local!(block, :phi_raw), _rk_block_local!(block, :phi)
    state, eps = _rk_block_local!(block, :state), _rk_block_local!(block, :eps)
    t = _rk_block_local!(block, :t)
    carry = Expr(:(=), Expr(:ref, state, t), Expr(:call, :+,
        Expr(:call, :*, phi, Expr(:ref, state, Expr(:call, :-, t, 1))), eps))
    loop = Expr(:for, Expr(:(=), t, Expr(:call, :(:), 2, T)),
        Expr(:block, Expr(:call, :~, eps, Expr(:call, :Normal, 0.0, 1.0)), carry))
    push!(block.statements, Expr(:call, :~, phi_raw, Expr(:call, :Normal, 0.0, 1.0)),
        Expr(:(=), phi, Expr(:call, :tanh, phi_raw)),
        Expr(:macrocall, Symbol("@scan"), LineNumberNode(0), Expr(:block,
            Expr(:call, :~, Expr(:ref, state, 1), Expr(:call, :Normal, 0.0, 1.0)), loop)))
    doc = @_rk_definition_doc """
        An AR(1) latent path over `$T` steps, non-centered.

        Draws `$phi_raw ~ Normal(0, 1)` with persistence `$phi = tanh($phi_raw)`, then
        `$state[1] ~ Normal(0, 1)` and `$state[$t] = $phi * $state[$t - 1] + $eps` with
        `$eps ~ Normal(0, 1)`. Returns the path `$state`."""
    _rk_ast_block_call!(definitions, taken, "brm_ar1", block, state; doc),
        (_rk_scan_draws(state),)
end

function _rk_ast_ar_names(plan::_RKStructuralPlan)
    names = Set{Symbol}()
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :ar || continue
        options = term.options
        push!(names, options.state, options.phi, options.phi_raw,
            options.eps)
    end
    names
end

# A differenced AR(1) path, as StanBlocks' `_sb_dar1`: persistence and scale
# priors with the zero-started recurrence over standardized innovations,
# returning the level path.
function _rk_ast_dar_block!(definitions, taken, term, nsteps; bindings=Pair{Symbol,Any}[])
    options = term.options
    beta_prior = _rk_ast_param_law(options.beta_param, bindings, taken)
    sigma_prior = _rk_ast_param_law(options.sigma_param, bindings, taken)
    block = _rk_block_body(beta_prior, sigma_prior)
    T = _rk_block_argument!(block, :T, nsteps)
    beta_prior, sigma_prior = _rk_block_derived_inputs!(block, beta_prior, sigma_prior)
    beta, sigma = _rk_block_local!(block, :beta), _rk_block_local!(block, :sigma)
    level, increment = _rk_block_local!(block, :level), _rk_block_local!(block, :increment)
    innovation, t = _rk_block_local!(block, :innovation), _rk_block_local!(block, :t)
    previous = Expr(:call, :-, t, 1)
    body = Expr(:block,
        Expr(:call, :~, innovation, Expr(:call, :Normal, 0, 1)),
        Expr(:(=), Expr(:ref, increment, t), Expr(:call, :+,
            Expr(:call, :*, beta, Expr(:ref, increment, previous)),
            Expr(:call, :*, sigma, innovation))),
        Expr(:(=), Expr(:ref, level, t), Expr(:call, :+,
            Expr(:ref, level, previous), Expr(:ref, increment, t))))
    push!(block.statements, _rk_ast_hyper_statement(beta, beta_prior),
        _rk_ast_hyper_statement(sigma, sigma_prior),
        Expr(:macrocall, Symbol("@scan"), LineNumberNode(0), Expr(:block,
            Expr(:(=), Expr(:ref, level, 1), 0.0),
            Expr(:(=), Expr(:ref, increment, 1), 0.0),
            Expr(:for, Expr(:(=), t, Expr(:call, :(:), 2, T)), body))))
    doc = @_rk_definition_doc """
        A differenced AR(1) level path over `$T` steps (`dar`).

        Draws the persistence `$beta` and innovation scale `$sigma` from their priors.
        The path starts at `$level[1] = $increment[1] = 0`; then
        `$increment[$t] = $beta * $increment[$t - 1] + $sigma * $innovation` with
        `$innovation ~ Normal(0, 1)`, and `$level[$t] = $level[$t - 1] + $increment[$t]`.
        Returns the level path `$level`."""
    _rk_ast_block_call!(definitions, taken, "brm_differenced_ar1", block, level; doc),
        (; ar=beta, sigma), (_rk_scan_draws(level),)
end

# An areal field, as StanBlocks' `_sb_car_icar` / `_sb_car_bym2`: the ICAR field
# over the structured areas with one soft sum-to-zero per connected component,
# alone or in the BYM2 convolution, returning each row's area effect. The
# components' starts and sizes are data (the fitted graph's, which a replay
# keeps), so the number of areas and the components are inputs and every graph
# of one declaration is one program (principle `0ikeidi`): `phi` has
# `sum(comp_size)` entries and the components' sums are one vector factor
# `Normal.(0, 0.001 .* comp_size)` (RKPPL 0.1.145), as `rkppl_model(:car_bym2)`
# spells it. Islands read the zero padding slot of `phi`. A scaled ICAR field
# (`scaled=true`) is the BYM2 field with its mixing share held at 1:
# `sigma .* (sqrt.(inv_scale) .* phi_full .+ vcat(theta, 0.0)[island_pos])`, one
# standard-normal `theta` per island, whose number is the length of the data
# vector `island_nodes`, so a graph without islands is the same program.
function _rk_ast_car_block!(definitions, taken, term, positions; indices=nothing,
        bindings=Pair{Symbol,Any}[], laws=nothing)
    options = term.options
    bym2 = options.type === :bym2
    scaled = _brm_car_scaled_icar(options)
    separation = get(options, :separation, nothing)
    base = bym2 ? "brm_car_bym2" : scaled ? "brm_car_icar_scaled" : "brm_car_icar"
    stated = separation !== nothing && _rk_states_law(laws, base)
    sigma_prior = _rk_ast_positive_prior(options.sigma_param, bindings, taken)
    rho_prior = bym2 ? _rk_ast_param_law(options.rho_param, bindings, taken) : nothing
    block = bym2 ? _rk_block_body(sigma_prior, rho_prior) : _rk_block_body(sigma_prior)
    sigma_prior, rho_prior = _rk_block_derived_inputs!(block, sigma_prior, rho_prior)
    if separation === nothing || stated
        node1 = _rk_block_argument!(block, :node1, options.node1)
        node2 = _rk_block_argument!(block, :node2, options.node2)
    end
    struct_pos = _rk_block_argument!(block, :struct_pos, options.struct_pos)
    rows = _rk_block_argument!(block, :area, positions)
    if separation === nothing || stated
        comp_start = _rk_block_argument!(block, :comp_start, options.comp_start)
        comp_size = _rk_block_argument!(block, :comp_size, options.comp_size)
    end
    if bym2
        inv_scale = _rk_block_argument!(block, :inv_scale, options.inv_scale)
        is_struct = _rk_block_argument!(block, :is_struct, options.is_struct)
    elseif scaled
        inv_scale = _rk_block_argument!(block, :inv_scale, options.inv_scale)
        island_pos = _rk_block_argument!(block, :island_pos, options.island_pos)
        island_nodes = _rk_block_argument!(block, :island_nodes, options.island_nodes)
    end
    arguments = separation === nothing ? nothing :
        _rk_ast_car_separation_arguments!(block, separation, indices)
    sigma, phi = _rk_block_local!(block, :sigma), _rk_block_local!(block, :phi)
    field = _rk_block_local!(block, :phi_full)
    effects = _rk_block_local!(block, :effects)
    push!(block.statements, _rk_ast_hyper_statement(sigma, sigma_prior))
    if bym2
        rho, theta = _rk_block_local!(block, :rho), _rk_block_local!(block, :theta)
        push!(block.statements, _rk_ast_hyper_statement(rho, rho_prior),
            Expr(:call, :.~, Expr(:ref, theta, Expr(:call, :axes, inv_scale, 1)),
                _rk_ast_dotted(:Normal, 0, 1)))
    elseif scaled
        theta = _rk_block_local!(block, :theta)
        push!(block.statements,
            Expr(:call, :.~, Expr(:ref, theta, Expr(:call, :axes, island_nodes, 1)),
                _rk_ast_dotted(:Normal, 0, 1)))
    end
    overlay = Any[]
    separated = (;)
    if separation !== nothing
        first_separated = length(block.statements) + 1
        separated = _rk_ast_car_separated!(definitions, taken, bindings, block,
            separation, arguments, phi)
        if stated
            append!(overlay, block.statements[first_separated:end])
            resize!(block.statements, first_separated - 1)
        end
    end
    if separation === nothing || stated
        S, cs = _rk_block_local!(block, :S), _rk_block_local!(block, :cs)
        totals = _rk_block_local!(block, :phi_sums)
        push!(block.statements,
            Expr(:(=), S, Expr(:call, :sum, comp_size)),
            Expr(:call, :~, Expr(:ref, phi, Expr(:call, :(:), 1, S)),
                Expr(:call, :ICAR, node1, node2)),
            Expr(:(=), cs, Expr(:call, :cumsum, Expr(:call, :vcat, 0.0, phi))),
            Expr(:(=), totals, Expr(:call, :.-,
                Expr(:ref, cs, Expr(:call, :.+, comp_start, comp_size)),
                Expr(:ref, cs, comp_start))),
            Expr(:call, :.~, totals,
                _rk_ast_dotted(:Normal, 0.0, Expr(:call, :.*, 0.001, comp_size))))
        # The separated shared-coordinate law already includes this density.
        # Replacing `phi` alone would retain it and count it twice.
        stated && push!(overlay, Expr(:macrocall, Symbol("@remove_factor"), nothing, totals))
    end
    push!(block.statements,
        Expr(:(=), field, Expr(:ref, Expr(:call, :vcat, phi, 0.0), struct_pos)))
    if scaled
        # Every `vcat` operand is a local of its own (see `_rk_ast_car_separated!`).
        island_effects = _rk_block_local!(block, :theta_full)
        push!(block.statements, Expr(:(=), island_effects,
            Expr(:ref, Expr(:call, :vcat, theta, 0.0), island_pos)))
    end
    # As in rkppl_model(:car_bym2), keep the zero scale of an island
    # outside the square root differentiated with respect to rho.
    value = scaled ?
        Expr(:call, :.*, sigma, Expr(:call, :.+,
            Expr(:call, :.*, _rk_ast_dotted(:sqrt, inv_scale), field), island_effects)) :
        bym2 ?
        Expr(:call, :.*, sigma, Expr(:call, :.+,
            Expr(:call, :.*, Expr(:call, :.*, Expr(:call, :sqrt, rho),
                _rk_ast_dotted(:sqrt, inv_scale)), field),
            Expr(:call, :.*, _rk_ast_dotted(:sqrt, Expr(:call, :.-, 1.0,
                Expr(:call, :.*, rho, is_struct))), theta))) :
        Expr(:call, :.*, sigma, field)
    push!(block.statements, Expr(:(=), effects, value))
    structured = separation === nothing || stated ?
        "the ICAR field `$phi ~ ICAR(node1, node2)` over the areas' adjacency, with a soft sum-to-zero per connected component" :
        "the ICAR field `$phi`, separated into independent parts"
    doc = scaled ? @_rk_definition_doc("""
        An areal (`car`) effect, the variance-scaled intrinsic CAR (ICAR) field.

        Draws the marginal SD `$sigma`, one standard-normal island effect `$theta`
        per island and $structured. Returns each row's area effect,
        `$sigma .* (sqrt.(inv_scale) .* $field .+ $island_effects)` at the row's area
        `$rows`, where `inv_scale` is `1 / s_c` of the area's connected component.""") :
        @_rk_definition_doc """
        An areal (`car`) effect$(bym2 ? " in the BYM2 convolution" : ", intrinsic CAR (ICAR)").

        Draws the scale `$sigma`$(bym2 ? ", the mixing weight `$rho`, unstructured effects `$theta ~ Normal(0, 1)`" : "")
        and $structured. The structured part is zero on islands. Returns each row's area effect,
        $(bym2 ? "`$sigma .* (sqrt($rho) .* sqrt.(inv_scale) .* $field .+ sqrt.(1 .- $rho .* is_struct) .* $theta)`" :
            "`$sigma .* $field`") at the row's area `$rows`."""
    call = _rk_ast_block_call!(definitions, taken, base,
        block, Expr(:ref, effects, rows); doc)
    stated && _rk_record_law!(laws, first(call.args), overlay)
    locals = bym2 ? (; sigma, rho, phi, theta, separated...) :
        scaled ? (; sigma, phi, theta, separated...) : (; sigma, phi, separated...)
    call, locals
end

# A separated field's gathers (`means[msrc]`, `scaled[read_1]`, `phi[first]`, …)
# read model-level vectors, so their indices are positions a data-only call
# computes (a gather by a data column would be an observation column), and its
# coefficients are numbers one computes (a broadcast against a data column would
# be one too). Returns each column's computed name.
function _rk_ast_car_separation_indices!(statements, definitions, taken, term)
    separation = get(term.options, :separation, nothing)
    separation === nothing && return nothing
    indices = Dict{Symbol,Symbol}()
    function computed!(recipe, suffix, columns)
        for column in columns
            column === nothing && continue
            name = _rk_ast_fresh_name(string(column, suffix), taken)
            push!(statements, Expr(:(=), name, _rk_ast_statistical_call!(definitions,
                taken, recipe, column; kernel=true)))
            indices[column] = name
        end
    end
    computed!(:brm_positions, "_positions", (separation.msrc, separation.reads...,
        separation.edge_first, separation.edge_second, separation.cancel))
    computed!(:brm_values, "_values", (separation.left, separation.right))
    indices
end

# The data of a separated field (`RKBRMI(brmi; car_units)`, `_brm_car_separation`):
# the shared coordinates' law and map, the field's map, and the units' terms;
# the gathers' indices are their computed positions (`indices`).
function _rk_ast_car_separation_arguments!(block, separation, indices)
    argument(base, value) = value === nothing ? nothing :
        _rk_block_argument!(block, base, get(indices, value, value))
    (; last=argument(:last, separation.last), scale=argument(:scale, separation.scale),
       weight=argument(:weight, separation.weight),
       shared_first=argument(:shared_first, separation.shared_first),
       shared_second=argument(:shared_second, separation.shared_second),
       msrc=argument(:msrc, separation.msrc),
       reads=Tuple(argument(Symbol(:read_, l), r) for (l, r) in enumerate(separation.reads)),
       left=argument(:left, separation.left), right=argument(:right, separation.right),
       edge_first=argument(:edge_first, separation.edge_first),
       edge_second=argument(:edge_second, separation.edge_second),
       cancel=argument(:cancel, separation.cancel),
       terms=argument(:terms, separation.terms))
end

# The separated field in graph order (`_brm_car_field`): the shared values
# `x` from the shared coordinates `w ~ _BRMCarShared(…)`, each unit's draws
# `z_u` standard normal (one declaration per unit: RKPPL reads a declared array
# whole or at literal positions), and
#
#     phi = vcat(x, 0.001 .* zext)[msrc] .+ scaled[read_1] .+ … .+ scaled[read_L],
#
# `zext = vcat(z_1, …, 0.0)`, `scaled = vcat(left .* zext, right .* zext)`, each
# area from its mean and the Haar splits holding it, gathers ReactiveKernels
# computes at the rows a cell reads. The units' terms (`_brm_car_unit_terms`: the
# edges that read draws, and `+½ z²` for each plane draw) are observed as log
# weights of their placeholders.
function _rk_ast_car_separated!(definitions, taken, bindings, block, separation,
        arguments, phi)
    m = separation.m
    w = m == 0 ? nothing : _rk_block_local!(block, :w)
    x = m == 0 ? nothing : _rk_block_local!(block, :x)
    if m > 0
        law = _rk_value_callee!(bindings, _BRMCarShared, taken)
        push!(block.statements,
            Expr(:call, :~, Expr(:ref, w, Expr(:call, :(:), 1, m)),
                Expr(:call, law, arguments.last, arguments.scale, arguments.weight,
                    arguments.shared_first, arguments.shared_second)))
        # Expose the linear shared-value map by row. Its integer lists and
        # coefficients depend only on data and are computed at binding; a
        # partition computes just the shared values its areas read.
        rows = _rk_block_local!(block, :shared_rows)
        coefficients = _rk_block_local!(block, :shared_coefficients)
        row_ids = _rk_block_local!(block, :shared_ids)
        push!(block.statements,
            Expr(:(=), rows, _rk_ast_statistical_call!(definitions, taken,
                :brm_car_shared_rows, arguments.last)),
            Expr(:(=), coefficients, _rk_ast_statistical_call!(definitions, taken,
                :brm_car_shared_coefficients, arguments.last, arguments.scale,
                arguments.weight)),
            Expr(:(=), row_ids, Expr(:call, :eachindex, arguments.last)),
            Expr(:(=), x, _rk_ast_statistical_call!(definitions, taken,
                :brm_car_shared_local, w, rows, coefficients, row_ids; kernel=true)))
    end
    z = map(separation.blocks) do b
        b.ndraws == 0 && return nothing
        draws = _rk_block_local!(block, Symbol(:z_, b.unit))
        push!(block.statements, Expr(:call, :.~,
            Expr(:ref, draws, Expr(:call, :(:), 1, b.ndraws)), _rk_ast_dotted(:Normal, 0, 1)))
        draws
    end
    # Every `vcat` operand is a local of its own: ReactiveKernels computes a
    # `vcat` of values at the rows a cell reads, but an inline call as an
    # operand (`vcat(x, 0.001 .* zext)`) has no row form, and then the whole
    # field, every draw, is computed in each cell.
    zext = _rk_block_local!(block, :zext)
    push!(block.statements, Expr(:(=), zext,
        Expr(:call, :vcat, filter(!isnothing, collect(Any, z))..., 0.0)))
    mean_draws = _rk_block_local!(block, m == 0 ? :means : :mean_draws)
    push!(block.statements, Expr(:(=), mean_draws, Expr(:call, :.*, 0.001, zext)))
    means = mean_draws
    if m > 0
        means = _rk_block_local!(block, :means)
        push!(block.statements, Expr(:(=), means, Expr(:call, :vcat, x, mean_draws)))
    end
    field = Expr(:ref, means, arguments.msrc)
    if !isempty(arguments.reads)
        halves = map((:left_scaled => arguments.left, :right_scaled => arguments.right)) do (name, coefficients)
            half = _rk_block_local!(block, name)
            push!(block.statements, Expr(:(=), half, Expr(:call, :.*, coefficients, zext)))
            half
        end
        scaled = _rk_block_local!(block, :scaled)
        push!(block.statements, Expr(:(=), scaled, Expr(:call, :vcat, halves...)))
        field = foldl((a, r) -> Expr(:call, :.+, a, Expr(:ref, scaled, r)), arguments.reads;
            init=field)
    end
    push!(block.statements, Expr(:(=), phi, field))
    if arguments.terms !== nothing
        parts = Any[]
        if arguments.edge_first !== nothing
            edges = _rk_block_local!(block, :edge_terms)
            push!(block.statements, Expr(:(=), edges, Expr(:call, :.*, -0.5,
                Expr(:call, :.^, Expr(:call, :.-, Expr(:ref, phi, arguments.edge_first),
                    Expr(:ref, phi, arguments.edge_second)), 2))))
            push!(parts, edges)
        end
        if arguments.cancel !== nothing
            # every draw's term, then the gather on its own: a gather feeding a
            # dotted term becomes a plate argument computed whole, and with it
            # every draw
            squares = _rk_block_local!(block, :draw_squares)
            cancels = _rk_block_local!(block, :cancel_terms)
            push!(block.statements,
                Expr(:(=), squares, Expr(:call, :.*, 0.5, Expr(:call, :.^, zext, 2))),
                Expr(:(=), cancels, Expr(:ref, squares, arguments.cancel)))
            push!(parts, cancels)
        end
        terms = length(parts) == 1 ? only(parts) : _rk_block_local!(block, :unit_terms)
        length(parts) == 1 || push!(block.statements,
            Expr(:(=), terms, Expr(:call, :vcat, parts...)))
        push!(block.statements, Expr(:call, :.~, arguments.terms, Expr(:.,
            _rk_value_callee!(bindings, _BRMLogWeight, taken), Expr(:tuple, terms))))
    end
    # each block's draw declaration, aligned with `separation.blocks`
    (; w, z=Tuple(z))
end

function _rk_ast_car_names(plan::_RKStructuralPlan)
    Set{Symbol}(term.options.value for predictor in _brm_statements(plan.predictors)
        for term in predictor.terms if term.kind === :car)
end

# A grouped stationary AR(1) walk, as StanBlocks' `_sb_cdar`: the marginal SD
# `sigma`, the persistence `rho` and standardized innovations `eta` (groups ×
# steps), with SB's recurrence per group, `d[1] = sigma e[1]`,
# `d[w] = rho d[w - 1] + sigma sqrt(1 - rho^2) e[w]` (`e` the group's row of
# `L eta`). It costs O(P W) per evaluation (user direction `0v0xrxl`: never
# quadratic). P and W are the lengths of the fitted groups and steps, which are
# inputs, so every dataset of one declaration is one program (user principle
# `0ikeidi`). Each row reads its group's walk at its step (their positions
# `group_rows`, `step_rows` in the fitted levels).
function _rk_ast_cdar_block!(definitions, taken, term, group_rows, step_rows,
        group_levels, step_levels; bindings=Pair{Symbol,Any}[])
    options = term.options
    sigma_prior = _rk_ast_positive_prior(options.sigma_param, bindings, taken)
    rho_prior = _rk_ast_param_law(options.rho_param, bindings, taken)
    block = _rk_block_body(sigma_prior, rho_prior)
    sigma_prior, rho_prior = _rk_block_derived_inputs!(block, sigma_prior, rho_prior)
    group_position = _rk_block_argument!(block, :group, group_rows)
    step_position = _rk_block_argument!(block, :step, step_rows)
    groups = _rk_block_argument!(block, :groups, group_levels)
    steps = _rk_block_argument!(block, :steps, step_levels)
    factor_values = options.factor === nothing ? nothing :
        _rk_block_argument!(block, :factor_values, options.factor)
    P, W = _rk_block_local!(block, :P), _rk_block_local!(block, :W)
    sigma, rho = _rk_block_local!(block, :sigma), _rk_block_local!(block, :rho)
    eta, value = _rk_block_local!(block, :eta), _rk_block_local!(block, :value)
    push!(block.statements, _rk_ast_hyper_statement(sigma, sigma_prior),
        _rk_ast_hyper_statement(rho, rho_prior),
        Expr(:(=), P, Expr(:call, :length, groups)),
        Expr(:(=), W, Expr(:call, :length, steps)))
    if get(options, :field_coordinates, false)
        # Private Laplace frame: standardized states, with the same packed
        # names as the public innovations. Its proper AR(1) density includes
        # the change-of-variables normalizer. Each row reads just one state.
        first_state, differences, scale, index = (_rk_block_local!(block, key)
            for key in (:first_state, :differences, :scale, :index))
        statements = quote
            $eta[1:$P, 1:$W] .~ Flat.()
            $first_state = $eta[:, 1]
            $first_state .~ Normal.(0, 1)
            $differences = $eta[:, 2:$W] .- $rho .* $eta[:, 1:($W - 1)]
            $scale = sqrt(1.0 - $rho^2)
            $differences .~ Normal.(0, $scale)
            $index = $group_position .+ $P .* ($step_position .- 1)
            $value = $sigma .* vec($eta)[$index]
        end
        append!(block.statements, Base.remove_linenums!(statements).args)
        doc = @_rk_definition_doc """
            Private stationary AR(1) state coordinates for Laplace integration.
            Each group starts at Normal(0, 1), with subsequent conditional
            mean rho times its preceding state and variance 1 - rho^2.
            Returns sigma times each row's state.
            """
        call = _rk_ast_block_call!(definitions, taken, "brm_cdar", block, value; doc)
        return call, (; sigma, rho, eta)
    end
    push!(block.statements,
        Expr(:call, :.~, Expr(:ref, eta, Expr(:call, :(:), 1, P), Expr(:call, :(:), 1, W)),
            _rk_ast_dotted(:Normal, 0, 1)))
    innovations = eta
    if factor_values !== nothing
        L = _rk_block_local!(block, :L)
        # Sparse, so the factor declares which groups it couples: a cell reads
        # `eta` only at the columns its row stores (ReactiveKernels 0.1.77 / RKPPL 0.1.85), and a
        # `cor=` coupling groups only within a unit stays local to that unit. A
        # dense factor's zeros remove no read. The product is a statement of its
        # own, so it is computed at the rows a cell reads.
        push!(block.statements, Expr(:(=), L, Expr(:call,
            Expr(:., :BayesianRegressionModels, QuoteNode(:sparse)),
            Expr(:call, :reshape, factor_values, P, P))))
        innovations = _rk_block_local!(block, :correlated)
        push!(block.statements, Expr(:(=), innovations, Expr(:call, :*, L, eta)))
    end
    # One recurrence per group over its own innovations, so a cell computes
    # only its group's walk; each row then reads its group's walk at its step.
    # RKPPL takes a whole-array helper with nested plates and scans as a
    # caller-owned function, not as `plate(...) do` in a model body
    # (rkppl-use §13: retired in RKPPL 0.2, refused by 0.1), so the walk is a
    # shared RK kernel the block calls.
    walk_body = Base.remove_linenums!(quote
        scale = sqrt(1.0 - rho^2)
        # Group g's innovations sit at `rows[g] = [g, g + P, …]` of the
        # column-major grid (bound data, `brm_walk_rows`); a cell gathers them
        # there, so it reads only its own group's.
        flat = vec(innovations)
        walk = $(_rk_ast_graph_plate([:rows], [:r], Base.remove_linenums!(quote
            e = flat[r]
            path = ReactiveKernels.scan(e, 1:length(r); init = 0.0) do d, x, w
                next = rho * d + sigma * ifelse(w == 1, 1.0, scale) * x
                return (next, next)
            end
            path
        end)))
        values = $(_rk_ast_graph_plate([:group, :step], [:g, :s], :(walk[g][s])))
        return values
    end)
    walk_doc = @_rk_definition_doc """
        A grouped stationary AR(1) walk (`cdar`), one recurrence per group.

        `innovations` holds one row per group and one column per step; `rows[g]` are
        group `g`'s positions in it, column-major. Each group's walk is
        `d[1] = sigma * e[1]`, `d[w] = rho * d[w - 1] + sigma * sqrt(1 - rho^2) * e[w]`
        (`e` its row), in O(groups × steps). Returns each row's value at its group
        position `group` and step position `step`."""
    walker = _rk_ast_shared_definition!(definitions, taken, :brm_cdar_walk,
        [:innovations, :sigma, :rho, :rows, :group, :step], walk_body; kernel=true,
        doc=walk_doc)
    rows = _rk_block_local!(block, :rows)
    push!(block.statements, Expr(:(=), rows, Expr(:call, :brm_walk_rows, P, W)),
        Expr(:(=), value, Expr(:call, walker, innovations, sigma, rho, rows,
            group_position, step_position)))
    correlated = factor_values === nothing ? "" :
        ", correlated across groups by the sparse factor `$(innovations === eta ? "" : "L")`"
    doc = @_rk_definition_doc """
        Stationary AR(1) deviations per group (`cdar`), one recurrence per group.

        Draws the marginal scale `$sigma`, the persistence `$rho` and standardized
        innovations `$eta[1:$P, 1:$W] ~ Normal(0, 1)`$correlated: one row per fitted group
        `$groups`, one column per fitted step `$steps`. Each group's walk is
        `d[1] = $sigma * e[1]`, `d[w] = $rho * d[w - 1] + $sigma * sqrt(1 - $rho^2) * e[w]`
        (`e` its innovations), computed in O(groups × steps). Returns each row's value at
        its group `$group_position` and step `$step_position`."""
    call = _rk_ast_block_call!(definitions, taken, "brm_cdar", block, value; doc)
    call, (; sigma, rho, eta)
end

# A single-path random walk, as StanBlocks' `_sb_rw1` / `_sb_rw2` / `_sb_rw_sum`.
# Its `n` steps are the fitted levels of the time column, an input, so every
# grid of one declaration is one program (user principle `0ikeidi`); each row
# reads the walk at its step (`step_rows`, positions in the fitted levels).
# A zero-start walk draws its `n - 1` standardized innovations `z` and integrates
# them once (order 1) or twice (order 2) from 0. An intrinsic walk puts a
# standard normal prior on its standardized differences and a soft constraint
# on its mean. Order 2 has a flat physical slope. Its public basis separates
# the slope and level and rescales the curvature. Sparse integration can use
# standardized field values, where the flat slope contributes log(sigma).
function _rk_ast_rw_block!(definitions, taken, term, step_rows, step_levels;
        bindings=Pair{Symbol,Any}[])
    options = term.options
    order, sum_to_zero = options.order, options.sum_to_zero
    sigma_prior = _rk_ast_positive_prior(options.sigma_param, bindings, taken)
    block = _rk_block_body(sigma_prior)
    sigma_prior, = _rk_block_derived_inputs!(block, sigma_prior)
    step_position = _rk_block_argument!(block, :step, step_rows)
    steps = _rk_block_argument!(block, :steps, step_levels)
    n, sigma = _rk_block_local!(block, :n), _rk_block_local!(block, :sigma)
    path, value = _rk_block_local!(block, :path), _rk_block_local!(block, :value)
    push!(block.statements, _rk_ast_hyper_statement(sigma, sigma_prior),
        Expr(:(=), n, Expr(:call, :length, steps)))
    if sum_to_zero && order == 2 && !get(options, :field_coordinates, false)
        basis, transformed, differences, roughness, level, jac_scale = (_rk_block_local!(block, key) for key in
            (:basis, :transformed, :differences, :roughness, :level, :jac_scale))
        # Multiplying both the level and its SD by n retains the original
        # absolute density's 1/n constant. The slope has Lebesgue measure.
        # Spread the determinant across the Gaussian roughness factors. Scoring
        # s*r at SD s contributes log|T| when s = exp(-log|T|/(n-2)).
        statements = quote
            $basis[1:$n] .~ Flat.()
            $transformed = brm_rw2_transform($sigma, $basis)
            $differences = first($transformed, $n)
            $jac_scale = exp(-last($transformed) / ($n - 2))
            $roughness = $jac_scale .* last($differences, $n - 2)
            $roughness .~ Normal.(0, $jac_scale)
            $level = $n * $basis[1]
            $level ~ Normal(0, 1.0 * $n)
            $path = brm_rw2_basis_path($sigma, $differences)
            $value = $path[$step_position]
        end
        append!(block.statements, Base.remove_linenums!(statements).args)
        locals = (; sigma, basis)
        doc = @_rk_definition_doc """
            An intrinsic second-order walk. The first coordinate is the standardized
            mean, the second is the flat physical slope per step, and the remaining
            coordinates map to standardized second differences through a scale-dependent
            banded factor. Returns the fitted path
            at each row's step."""
    elseif sum_to_zero
        phi, d = _rk_block_local!(block, order == 2 ? :basis : :phi), _rk_block_local!(block, :d)
        total = _rk_block_local!(block, :total)
        slice(lo, hi) = Expr(:ref, phi, Expr(:call, :(:), lo,
            hi == 0 ? n : Expr(:call, :-, n, hi)))
        differences = order == 1 ? Expr(:call, :.-, slice(2, 0), slice(1, 1)) :
            Expr(:call, :.+, Expr(:call, :.-, slice(3, 0),
                Expr(:call, :.*, 2.0, slice(2, 1))), slice(1, 2))
        push!(block.statements,
            Expr(:call, :.~, Expr(:ref, phi, Expr(:call, :(:), 1, n)), _rk_ast_dotted(:Flat)),
            Expr(:(=), d, differences),
            Expr(:call, :.~, d, _rk_ast_dotted(:Normal, 0, 1)),
            Expr(:(=), total, Expr(:call, :sum, phi)),
            Expr(:call, :~, total, Expr(:call, :Normal, 0.0, Expr(:call, :*, 0.001, n))))
        if order == 2
            trend = _rk_block_local!(block, :trend)
            push!(block.statements,
                Expr(:(=), trend, Expr(:call, :*, 0.0, sigma)),
                Expr(:call, :~, trend, Expr(:call, :Exponential, Expr(:call, :/, 1.0, sigma))))
        end
        push!(block.statements, Expr(:(=), path, Expr(:call, :.*, sigma, phi)),
            Expr(:(=), value, Expr(:ref, path, step_position)))
        locals = order == 2 ? (; sigma, basis=phi) : (; sigma, phi)
        law = order == 1 ? "first differences" :
            "second differences `$phi[t+1] - 2$phi[t] + $phi[t-1]`"
        doc = @_rk_definition_doc """
            An intrinsic random walk of order $order with a soft sum-to-zero (`rw(...; order = $order, sum_to_zero = true)`).

            Draws the innovation scale `$sigma` and the standardized values `$phi`, one per
            fitted step `$steps`, flat; their $law are `Normal(0, 1)` and their sum is
            `Normal(0, 0.001 n)`$(order == 2 ? ", and `$trend ~ Exponential(1 / $sigma)` at 0 adds the flat linear trend's Jacobian `log($sigma)`" : "").
            Returns each row's value `$sigma * $phi` at its step `$step_position`."""
    else
        # The path is a recurrence: a shared RK kernel runs it as `cdar`'s walk
        # does, one group here, `brm_walk_rows(1, n - 1)`, so a cell (a row the
        # sparse Laplace evaluates) computes it inside an authored plate, which
        # has a row form; `cumsum` has none. The plate and scan sit in that
        # caller-owned kernel for the reason given at `cdar`. The scan
        # includes its zero start.
        z, rows = _rk_block_local!(block, :z), _rk_block_local!(block, :rows)
        scans = order == 1 ? Base.remove_linenums!(quote
            path = ReactiveKernels.scan(e; init = 0.0, include_init = true) do level, x
                next = level + sigma * x
                return (next, next)
            end
        end) : Base.remove_linenums!(quote
            increments = ReactiveKernels.scan(e; init = 0.0) do d, x
                next = d + sigma * x
                return (next, next)
            end
            path = ReactiveKernels.scan(increments; init = 0.0, include_init = true) do level, d
                next = level + d
                return (next, next)
            end
        end)
        walk_body = Base.remove_linenums!(quote
            flat = vec(innovations)
            walk = $(_rk_ast_graph_plate([:rows], [:r], Expr(:block,
                :(e = flat[r]), scans.args..., :path)))
            values = $(_rk_ast_graph_plate([:step], [:s], :(walk[1][s])))
            return values
        end)
        walk_doc = @_rk_definition_doc """
            A zero-start random walk of order $order (`rw`), as one group of a walk.

            `innovations` holds the walk's standardized innovations, `rows[1]` their
            positions. The walk is 0 at the first step, then $(order == 1 ?
                "adds `sigma * innovations[t]` per step" :
                "its increments, `sigma * innovations[1]` first, each add `sigma * innovations[t]`"),
            in O(steps). Returns each row's value at its step position `step`."""
        walker = _rk_ast_shared_definition!(definitions, taken,
            order == 1 ? :brm_rw_walk : :brm_rw2_walk,
            [:innovations, :sigma, :rows, :step], walk_body; kernel=true, doc=walk_doc)
        W = Expr(:call, :-, n, 1)
        push!(block.statements,
            Expr(:call, :.~, Expr(:ref, z, Expr(:call, :(:), 1, W)),
                _rk_ast_dotted(:Normal, 0, 1)),
            Expr(:(=), rows, Expr(:call, :brm_walk_rows, 1, W)),
            Expr(:(=), value, Expr(:call, walker, z, sigma, rows, step_position)))
        locals = (; sigma, z)
        doc = @_rk_definition_doc """
            A zero-start random walk of order $order (`rw(...$(order == 2 ? "; order = 2" : ""))`).

            Draws the innovation scale `$sigma` and standardized innovations
            `$z[1:n-1] ~ Normal(0, 1)` over the fitted steps `$steps`. The walk is 0 at the
            first step and $(order == 1 ? "adds `$sigma * $z[t]` per step" :
                "its increments, starting with `$sigma * $z[1]`, add `$sigma * $z[t]` per step").
            Returns each row's value at its step `$step_position`."""
    end
    call = _rk_ast_block_call!(definitions, taken, sum_to_zero ? "brm_rw_sum" : "brm_rw",
        block, value; doc)
    call, locals
end

# The values of the walk terms (`cdar`, `rw`), reserved program names.
function _rk_ast_cdar_names(plan::_RKStructuralPlan)
    Set{Symbol}(term.options.value for predictor in _brm_statements(plan.predictors)
        for term in predictor.terms if term.kind === :cdar || term.kind === :rw)
end

function _rk_ast_dar_names(plan::_RKStructuralPlan)
    names = Set{Symbol}()
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :dar || continue
        options = term.options
        push!(names, options.beta, options.sigma)
    end
    names
end

# Each row is one multivariate draw. The columns remain ordinary Julia
# vectors, and the covariance factor is shared explicitly across rows.
function _rk_ast_joint_response(response::_RKLikelihoodSpec,
        rename::Dict{Symbol,Symbol})
    outcomes = [response.response; response.extra_responses...]
    means = [get(rename, response.predictor, response.predictor);
        [get(rename, p, p) for p in response.extra_predictors]...]
    stem = response.factor
    stem === nothing && error(
        "RK backend: internal: joint response `$(response.label)` has " *
        "no factor stem")
    length(outcomes) == length(means) || error(
        "RK backend: internal: joint response `$(response.label)` has " *
        "$(length(outcomes)) outcomes but $(length(means)) means")
    _rk_ast_joint_rows(outcomes, means, stem)
end

function _rk_ast_joint_rows(outcomes, means, factor)
    rows(columns) = Expr(:call, :eachrow, Expr(:call, :hcat, columns...))
    Expr(:call, :.~, rows(outcomes),
        _rk_ast_dotted(:MvNormalCholesky, rows(means), Expr(:call, :Ref, factor)))
end

function _rk_ast_me_names(plan::_RKStructuralPlan)
    names = Set{Symbol}()
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :me || continue
        push!(names, term.options.latent)
    end
    names
end

# `coordinates`, when a vector, receives one semantic record per sampled
# declaration this emitter can address across backends
# (`_rk_coordinate_record!`, read by src/coordinate_transport.jl). Emission is
# otherwise unchanged; an unrecorded declaration is refused by the transport.
# A class-block predictor's value (`_brm_class_logits`): its intercept and
# continuous columns form one design matrix whose coefficients are
# `beta_pop[1:ncoef, 1:nclass]` (`_rk_ast_class_population_component!`), with
# `nclass = length(levels) - 1` read from the response's fitted level table.
function _rk_ast_class_block_predictor!(defs, stmts, taken, coordinates, predictor, lhs,
        response::_RKLikelihoodSpec, priors, fitted, fit_sources)
    prefix = "RK backend"
    key = response.response
    columns, laws, coefficients = Any[], _RKPopulationLaw[], NamedTuple[]
    for term in predictor.terms
        term.kind in (:intercept, :continuous) || error(
            "$prefix: internal: the class block of response `$key` holds a " *
            "`$(term.kind)` term; a class block holds an intercept and data columns")
        prior = get(priors, (predictor.name, term.addressee), nothing)
        prior === nothing && error(
            "RK backend: internal: no population prior for `$(predictor.name)` " *
            "addressee `$(term.addressee)`")
        _rk_ast_population_family(prior) || error(
            "$prefix: response `$key`: the class coefficients of " *
            "`$(term.addressee)` have the prior `$(first(prior))`; a concise " *
            "`CategoricalLogit(@brm(...))` takes " *
            "$(join(keys(_RK_POPULATION_FAMILIES), ", ")) coefficient laws")
        push!(columns, term.kind === :intercept ?
            Expr(:call, :ones, Expr(:call, :length, key)) : get(term.options, :matrix_column, only(term.columns)))
        push!(laws, prior)
        push!(coefficients, (; predictor=predictor.name, coefficient=term.addressee,
            response=key, nclass=response.n_levels - 1))
    end
    fit = get(fit_sources, key, nothing)
    fit === nothing && error(
        "$prefix: internal: response `$key` has no fit-role level input")
    levels = _rk_ast_fitted_value!(stmts, taken, fitted, :brm_fit_levels,
        Expr(:call, :brm_fit_levels, fit))
    nclass = _rk_ast_fresh_name(string(key, "_nonreference"), taken)
    push!(stmts, Expr(:(=), nclass, Expr(:call, :-, Expr(:call, :length, levels), 1)))
    target = _rk_ast_linked_target(predictor)
    name = _rk_ast_class_population_component!(defs, stmts, taken, coordinates,
        _rk_ast_fresh_name(string("pop_", target), taken), string("X_", target),
        columns, laws, coefficients, nclass)
    push!(stmts, Expr(:(=), lhs, name))
    name
end

# An omitted response has a column for its shape but no input value. Its
# sampling statement defines it, so it must precede any assignment reading
# it. Apply the same rule to the structural and value emitters.
function _rk_ordered_statements(stmts, defs, plan; kwargs...)
    data = Set{Symbol}(name for (name, value) in pairs(plan.columns)
        if !_rk_omitted_column(value))
    computed = Set{Symbol}()
    foreach(statement -> _rk_source_assignments!(computed, statement), stmts)
    _rk_order_value_statements(stmts, setdiff!(data, computed), defs;
        observed=_rk_conditioned_names(plan), kwargs...)
end
_rk_ast_operand_names!(names, _value) = names
_rk_ast_operand_names!(names, value::Symbol) = push!(names, value)
function _rk_ast_operand_names!(names, value::Expr)
    foreach(operand -> _rk_ast_operand_names!(names, operand),
        last(_rk_ast_value_operands(value)))
    names
end

function _rk_emit_ast(plan::_RKStructuralPlan, fused_heads::Bool=true;
        values::Bool=false, reserved=(), coordinates=nothing,
        lone_intercepts=Dict{Symbol,Any}(), documentation=(), collection_cell=false,
        literal_hsgp_levels=(;), laws=_rk_default_laws())
    # Collection-cell overlays start with law era 7.
    collection_cell && _rk_law_spelling() < 7 && (laws = nothing)
    taken = union(Set(keys(plan.columns)), Set(keys(_rk_input_bindings(plan))),
        Set(keys(_rk_generated_inputs(plan))),
        Set(p.name for p in _brm_statements(plan.parameters)),
        Set(a.name for a in _brm_statements(plan.assignments)),
        Set(p.name for p in _brm_statements(plan.predictors)),
        Set(d.name for d in plan.derived),
        Set(v.name for v in plan.vector_parameters),
        _rk_ast_spline_ids(plan),
        _rk_ast_hsgp_ids(plan),
        _rk_ast_gp_names(plan),
        _rk_ast_dar_names(plan),
        _rk_ast_car_names(plan),
        _rk_ast_cdar_names(plan),
        _rk_ast_ar_names(plan),
        _rk_ast_me_names(plan))
    union!(taken, (t.options.id for p in _brm_statements(plan.predictors) for t in p.terms
        if t.kind === :structured))
    union!(taken, reserved)
    union!(taken, (first(binding) for binding in _rk_extent_bindings(plan)))
    # Fitted values (group levels, R2D2 variances) read these fit-role twins.
    fit_sources = _rk_fit_sources(plan.derived)
    fitted = _RKFittedValues(Base.values(fit_sources))
    # A predictor sharing its name with a data column cannot keep it:
    # the program has one namespace, so the affine (definition and
    # response uses) is alpha-renamed. Unreachable via `@brm`
    # (observation discovery claims `P ~ …` as a likelihood whenever `P`
    # is observed data), but programmatic plans can still overlap.
    # A linked predictor `log(v) ~ …` is `v` on the response scale, on both
    # routes; its linear predictor is named as authored, `log_v`, and the
    # responses read that link-scale value (`PoissonLog.(log_v)`).
    rename = Dict{Symbol,Symbol}()
    for predictor in _brm_statements(plan.predictors)
        if predictor.link !== :identity
            # A predictor that is one smooth term draws it under this very
            # name (`_rk_smooth_term_id!`), so the name is already its own.
            linked = Symbol(_rk_ast_linked_target(predictor))
            rename[predictor.name] = _rk_ast_sole_smooth(predictor, linked) ? linked :
                _rk_ast_fresh_name(_rk_ast_linked_target(predictor), taken)
            continue
        end
        haskey(plan.columns, predictor.name) || continue
        fresh = Symbol(string(predictor.name), "_")
        while fresh in taken
            fresh = Symbol(string(fresh), "_")
        end
        push!(taken, fresh)
        rename[predictor.name] = fresh
    end
    priors = Dict{Tuple{Symbol,Symbol},_RKPopulationLaw}(
        (p.predictor, p.addressee) => (p.family, p.args)
        for p in plan.population_priors)
    ranef_draws, ranef_effects = _rk_ast_ranef_names!(plan, taken)
    r2d2s = Dict(rp.predictor => rp for rp in plan.r2d2_priors)
    hs_priors = Dict((p.predictor, p.addressee) =>
        (something(p.local_source, p.local_scale), something(p.global_source, p.global_scale))
        for p in plan.horseshoe_priors)
    hs_predictors =
        Set{Symbol}(p.predictor for p in plan.horseshoe_priors)
    response_for = Dict{Symbol,Symbol}()
    for response in plan.responses
        haskey(response_for, response.predictor) ||
            (response_for[response.predictor] = response.response)
    end
    defs = Expr[]
    bindings = Pair{Symbol,Any}[]
    stmts = Expr[]
    structured_blocks = Dict{Tuple{Symbol,Symbol},Any}()
    index_sources = Dict{Symbol,Tuple{Symbol,Any}}()
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        if haskey(term.options, :zero_source)
            push!(stmts, Expr(:(=), only(term.columns),
                Expr(:call, :zeros, Expr(:call, :length, term.options.zero_source))))
        elseif term.kind === :factor && haskey(term.options, :index)
            index_sources[term.options.index] = (only(term.columns),
                _RKLevelInput(term.options.level_input))
        elseif term.kind in (:monotonic, :monotonic_summand)
            index_sources[only(term.columns)] = (term.options.source,
                _RKLevelInput(term.options.level_input))
        elseif term.kind === :hsgp && haskey(term.options, :group_index)
            levels = haskey(term.options, :collection_levels) ?
                _RKLevelInput(term.options.collection_levels) :
                get(term.options, :group_fit_source, term.options.group_levels)
            index_sources[term.options.group_index] =
                (term.options.group_source, get(literal_hsgp_levels, term.options.group_index, levels))
        end
    end
    # Data-only assignments, their fit-role twins and the constants they read
    # come first: any term, index or fit may read them (`_rk_attach_data_assignments!`).
    for derived in plan.derived
        Meta.isexpr(derived.expression, :_rk_data_assignment) || continue
        expression = _rk_ast_data_expr!(defs, stmts, bindings, taken,
            only(derived.expression.args); fitted)
        push!(stmts, Expr(:(=), derived.name, expression))
    end
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :hsgp && _rk_ast_multigroup_fit!(defs, stmts, taken, term)
    end
    # The level set each index reads, by index: a grouped HSGP sizes its
    # per-level weights by it (`_rk_ast_hsgp_grouped`).
    level_sets = Dict{Symbol,Any}()
    for name in sort!(collect(keys(index_sources)); by=string)
        source, levels = index_sources[name]
        level_value = levels isa _RKLevelInput ? levels.name : levels isa Symbol ?
            _rk_ast_fitted_value!(stmts, taken, fitted, :brm_fit_levels,
                Expr(:call, :brm_fit_levels, levels)) : _rk_ast_level_values(levels)
        level_sets[name] = level_value
        call = _rk_ast_statistical_call!(defs, taken, :brm_prepared_indices,
            source, level_value; kernel=true)
        push!(stmts, Expr(:(=), name, call))
    end
    for derived in plan.derived
        # A fit-role input is bound data (`_rk_fit_twin!`), not a definition.
        derived.expression.head in (:_rk_fit_input, :_rk_data_assignment) && continue
        expression = _rk_ast_data_expr!(defs, stmts, bindings, taken, derived.expression;
            fitted)
        push!(stmts, Expr(:(=), derived.name, expression))
    end
    # Emit shared budgets once, before their population and group-level
    # consumers. All derived scales remain ordinary graph values.
    joint_priors = Dict{Tuple{Symbol,Symbol},_RKPopulationLaw}()
    level_indices = Dict{Tuple{Symbol,Symbol},Symbol}()
    # A plain block's group levels are a fitted value of its grouping's
    # fit-role column (`subject_fit_levels = brm_fit_levels(subject_fit)`),
    # read by every block over that grouping.
    # A joined `|ID|` block's levels are the joint levels of all its columns'
    # fit-role copies (`brm_joint_fit_levels`), keyed by those columns.
    level_sources = Dict{Any,Symbol}()
    for bucket in plan.ranef_buckets
        grouping = bucket.grouping
        grouping.form === :plain || continue
        key = _rk_level_source_key(grouping)
        (all(in(keys(fit_sources)), grouping.columns) && !haskey(level_sources, key)) ||
            continue
        recipe = _rk_joins_columns(grouping) ? :brm_joint_fit_levels : :brm_fit_levels
        level_sources[key] = _rk_ast_fitted_value!(stmts, taken, fitted, recipe,
            Expr(:call, recipe, (fit_sources[c] for c in grouping.columns)...))
    end
    for (bi, bucket) in enumerate(plan.ranef_buckets)
        bucket.decomposition === nothing && continue
        append!(stmts, _rk_ast_value_bucket(defs, bucket, ranef_draws[bi],
            ranef_effects, taken, bindings; level_indices, level_sources, collection_cell,
            predictors=plan.predictors, population_priors=joint_priors, coordinates, laws,
            fitted, fit_sources))
    end
    for (bi, bucket) in enumerate(plan.ranef_buckets)
        bucket.decomposition === nothing || continue
        # A completion reads the bucket that states the block's other margins.
        completed = bucket.completes === nothing ? nothing :
            ranef_draws[findfirst(b -> b.completes === nothing && b.id === bucket.id &&
                b.group === bucket.group, plan.ranef_buckets)]
        append!(stmts, _rk_ast_value_bucket(defs, bucket, ranef_draws[bi],
            ranef_effects, taken, bindings; level_indices, level_sources, coordinates, collection_cell,
            columns=plan.columns, laws, completed, r2d2s))
    end
    vector_priors = Dict(v.name => v for v in plan.vector_parameters)
    owned_vectors = Set{Symbol}()
    designs = Dict{Symbol,Any}()
    monotonic_joint = _rk_ast_monotonic_groups(plan, vector_priors, hs_priors, taken)
    class_blocks = Dict(r.predictor => r for r in plan.responses if r.class_rows)
    prior_data = Dict{Symbol,Any}(_rk_prior_array_name(v.source) => v.value
        for v in Base.values(plan.prior_reads))
    for predictor in _brm_statements(plan.predictors)
        lhs = get(rename, predictor.name, predictor.name)
        r2d2 = get(r2d2s, predictor.name, nothing)
        class_response = get(class_blocks, predictor.name, nothing)
        if class_response !== nothing
            (r2d2 !== nothing || predictor.name in hs_predictors ||
                any(key -> first(key) === predictor.name, keys(joint_priors))) && error(
                "RK backend: response `$(class_response.response)`: a concise " *
                "`CategoricalLogit(@brm(...))` class block takes one ordinary prior " *
                "per coefficient (`effect($(class_response.response), term) ~ law`); " *
                "R2D2, Horseshoe and shared budgets over its coefficients are not built")
            _rk_ast_class_block_predictor!(defs, stmts, taken, coordinates, predictor,
                lhs, class_response, priors, fitted, fit_sources)
            continue
        end
        hs_tau = nothing
        hs_scale = 1.0
        if predictor.name in hs_predictors
            scales = [something(p.global_source, p.global_scale)
                for p in plan.horseshoe_priors if p.predictor === predictor.name]
            shared = all(==(first(scales)), scales)
            # A coefficient's ratio to the shared scale reads no law, so a frozen
            # replay could not see a data field change it.
            shared || !any(scale -> scale isa Symbol, scales) || error(
                "RK backend: predictor `$(predictor.name)` reads its Horseshoe " *
                "`global_scale`s from different values ($(join(unique(scales), ", "))); " *
                "give its terms one data field, or literal scales")
            hs_scale = shared ? first(scales) : 1.0
            hs_tau = _rk_ast_fresh_name(string(predictor.name, "_tau"), taken)
            push!(stmts, Expr(:call, :~, hs_tau, Expr(:call, :HalfCauchy, hs_scale)))
            # RK's half-Cauchy scales are normalized, Stan's are not.
            _rk_coordinate_record!(coordinates, (; kind=:horseshoe_scale,
                predictor=predictor.name, declaration=hs_tau, logdensity_offset=log(2)))
        end
        coefs = Dict{Int,Symbol}()
        colactual = Dict{Int,Any}()
        refactual = Dict{Int,Any}()
        replacements = Dict{Int,Any}()
        population = Tuple{Int,Any,_RKPopulationLaw}[]
        matrix_axis = findfirst(t -> haskey(t.options, :matrix_column), predictor.terms)
        nrows = matrix_axis === nothing ? Expr(:call, :length, predictor.row_source) :
            Expr(:call, :size, predictor.terms[matrix_axis].options.matrix_column.source, 1)
        scalar_stmts = Expr[]
        monotonic_alpha(term) = only(vector_priors[term.options.increments].args)
        # A monotonic term's value: its column of a joint block, or its own
        # component. `prior` is the coefficient's law, `nothing` for a
        # coefficient-free contrast; `beta` says whether that coefficient pairs.
        function monotonic!(index, term, prior, head, beta)
            push!(owned_vectors, term.options.increments)
            joint = get(monotonic_joint.members, (predictor.name, index), nothing)
            if joint !== nothing
                read = Expr(:(=), joint.name,
                    Expr(:ref, joint.group.block, joint.group.column, joint.column))
                push!(stmts, read)
                push!(joint.group.entries, (; column=joint.column, predictor=predictor.name,
                    prior, beta, read, alpha=monotonic_alpha(term),
                    alpha_input=term.options.alpha_input,
                    nincr_input=term.options.nincr_input, start_term=term))
                return joint.name
            end
            name = _rk_ast_monotonic_component!(defs, stmts, taken,
                _rk_ast_monotonic_name(term, predictor, taken), only(term.columns),
                term.options.alpha_input, prior)
            _rk_coordinate_record!(coordinates, (; kind=:monotonic,
                declaration=name, predictor=predictor.name,
                head, source=term.options.source, beta))
            _rk_start_term_record!(coordinates, predictor.name, term, name,
                (; simplex=:simplex_incr))
            name
        end
        # A whole-predictor budget keeps the coefficient in the same
        # coordinates on both backends. Joint R2D2M2 budgets are separate.
        paired(term) = !haskey(joint_priors, (predictor.name, term.addressee))
        function scalar_coefficient!(index, term, override)
            coef = _rk_ast_coef_name(
                string(predictor.name, "_", term.addressee), taken)
            coefs[index] = coef
            prior = _rk_ast_population_law(override[1], override[2]...)
            _rk_population_record!(coordinates, paired(term), (; kind=:population,
                declaration=coef, predictor=predictor.name,
                coefficient=term.addressee, prior))
            Expr(:call, :~, coef, prior)
        end
        for (index, term) in enumerate(predictor.terms)
            kind = term.kind
            if _rk_model_offset(term)
                colactual[index] = _rk_offset_value_expr!(bindings, term.options.expression, taken)
            elseif kind in (:continuous, :factor, :monotonic, :monotonic_summand, :offset, :ar, :me)
                colactual[index] = only(term.columns)
            end
            if kind === :monotonic_summand
                refactual[index] = monotonic!(index, term, nothing, :mo1, false)
            elseif kind === :spline || kind === :hsgp || kind === :gmrf
                refactual[index] = term.options.id
            elseif kind === :structured
                refactual[index] = term.options.id
                append!(stmts, _rk_ast_structured_term(defs, term, structured_blocks,
                    taken, bindings))
            elseif kind === :gp
                refactual[index] = term.options.f
            elseif kind === :ar
                refactual[index] = term.options.state
            elseif kind === :me
                refactual[index] = term.options.latent
            elseif kind === :dar
                refactual[index] = _rk_ast_fresh_name(string(term.label, "_level"), taken)
                call, locals, draws = _rk_ast_dar_block!(defs,
                    taken, term, length(plan.columns[term.options.source]); bindings)
                push!(stmts, Expr(:call, :~, refactual[index], call))
                _rk_hyper_block_record!(coordinates, refactual[index], draws)
                _rk_start_term_record!(coordinates, predictor.name, term, refactual[index], locals)
            elseif kind === :car
                # rows find their graph position by the fitted area labels
                positions = _rk_ast_fresh_name(string(term.label, "_area"), taken)
                push!(stmts, Expr(:(=), positions, _rk_ast_statistical_call!(defs, taken,
                    :brm_sorted_positions, term.options.area, term.options.node_labels;
                    kernel=true)))
                indices = _rk_ast_car_separation_indices!(stmts, defs, taken, term)
                call, locals = _rk_ast_car_block!(defs, taken, term, positions; indices,
                    bindings, laws)
                refactual[index] = term.options.value
                push!(stmts, Expr(:call, :~, term.options.value, call))
                _rk_coordinate_record!(coordinates, (; kind=:car,
                    declaration=term.options.value, predictor=predictor.name,
                    area=term.options.source, type=term.options.type,
                    scaled=get(term.options, :scaled, term.options.type === :bym2),
                    n_island=get(term.options, :n_island, 0),
                    island_areas=get(term.options, :island_areas, Int[]), locals,
                    separation=get(term.options, :separation, nothing)))
                _rk_start_term_record!(coordinates, predictor.name, term, term.options.value,
                    term.options.type === :bym2 ?
                        (; sigma=locals.sigma, mixing=locals.rho) : (; sigma=locals.sigma))
            elseif kind === :cdar
                # The walk's groups and steps are fitted values of fit-role
                # inputs; rows find their positions in them by binary search.
                columns = (term.options.group, term.options.source)
                levels = map((term.options.group_fit, term.options.step_fit)) do fit
                    _rk_ast_fitted_value!(stmts, taken, fitted, :brm_fit_levels,
                        Expr(:call, :brm_fit_levels, fit))
                end
                rows = map(columns, levels) do column, labels
                    positions = _rk_ast_fresh_name(string(term.label, "_", column), taken)
                    push!(stmts, Expr(:(=), positions, _rk_ast_statistical_call!(defs,
                        taken, :brm_walk_positions, column, labels; kernel=true)))
                    positions
                end
                call, locals = _rk_ast_cdar_block!(defs, taken, term, rows..., levels...;
                    bindings)
                refactual[index] = term.options.value
                push!(stmts, Expr(:call, :~, term.options.value, call))
                _rk_coordinate_record!(coordinates, (; kind=:cdar,
                    declaration=term.options.value, predictor=predictor.name,
                    step=term.options.source, group=term.options.group,
                    levels=term.options.levels, steps=term.options.steps, rows,
                    cor_factor=term.options.L,
                    field_coordinates=get(term.options, :field_coordinates, false), locals))
                _rk_start_term_record!(coordinates, predictor.name, term, term.options.value,
                    (; sigma=locals.sigma, ar=locals.rho))
            elseif kind === :rw
                # The walk's steps are the fitted values of a fit-role input;
                # rows find their positions in them by binary search.
                steps = _rk_ast_fitted_value!(stmts, taken, fitted, :brm_fit_levels,
                    Expr(:call, :brm_fit_levels, term.options.step_fit))
                rows = _rk_ast_fresh_name(string(term.label, "_", term.options.source), taken)
                push!(stmts, Expr(:(=), rows, _rk_ast_statistical_call!(defs, taken,
                    :brm_walk_positions, term.options.source, steps; kernel=true)))
                call, locals = _rk_ast_rw_block!(defs, taken, term, rows, steps; bindings)
                refactual[index] = term.options.value
                push!(stmts, Expr(:call, :~, term.options.value, call))
                _rk_coordinate_record!(coordinates, (; kind=:rw,
                    declaration=term.options.value, predictor=predictor.name,
                    time=term.options.source, steps=term.options.steps,
                    order=term.options.order, sum_to_zero=term.options.sum_to_zero, locals))
                _rk_start_term_record!(coordinates, predictor.name, term, term.options.value,
                    (; sigma=locals.sigma))
            elseif kind === :ranef_gather
                refactual[index] = ranef_effects[(predictor.name,
                    term.options.bucket_group, term.options.bucket_id)]
            end
            (kind === :offset || kind === :ranef_gather ||
                kind === :spline || kind === :hsgp ||
                kind === :structured || kind === :gmrf ||
                kind === :gp || kind === :dar || kind === :car || kind === :cdar ||
                kind === :rw ||
                kind === :monotonic_summand) && continue
            hs_spec = get(hs_priors, (predictor.name, term.addressee),
                nothing)
            override = if hs_spec !== nothing
                nothing
            elseif haskey(joint_priors, (predictor.name, term.addressee))
                joint_priors[(predictor.name, term.addressee)]
            elseif r2d2 === nothing
                key = (predictor.name, term.addressee)
                haskey(priors, key) || error(
                    "RK backend: internal: no population prior for " *
                    "`$(predictor.name)` addressee `$(term.addressee)`")
                priors[key]
            else
                # R2D2 overrides are Normal-only by construction
                # (planner gate); normalize to the family shape here. The
                # budget allocates no share to a zero-width factor block.
                r2 = get(r2d2.overrides, term.addressee, nothing)
                # The variances read the columns' fit-role twins, frozen on
                # replay; a model-valued column (no twin) is read per draw.
                r2 === nothing ? (kind === :intercept ||
                        _rk_zero_width_factor(term) ? (:Normal, (0.0, 1.0)) :
                    (:Normal, (0.0, _rk_ast_r2d2_scale(r2d2, term.addressee,
                        kind === :factor ?
                            [_rk_ast_fitted_variance!(defs, stmts, taken, fitted,
                                _rk_ast_fitted_input!(fitted, _rk_ast_factor_indicator!(
                                    defs, stmts, taken, string(predictor.name, "_", label),
                                    term, j;
                                    column=_rk_fit_of(fit_sources, only(term.columns))),
                                    _rk_fit_of(fit_sources, only(term.columns))))
                                for (j, label) in enumerate(term.options.labels)] :
                            [_rk_ast_fitted_variance!(defs, stmts, taken, fitted,
                                _rk_fit_of(fit_sources, colactual[index]))];
                        scalar=kind !== :factor)))) :
                    (:Normal, r2)
            end
            if kind === :factor
                col = only(term.columns)
                K = length(_rk_grouping_levels(plan.columns[col]))
                coef = _rk_ast_coef_name(
                    string(predictor.name, "_", term.addressee), taken)
                refactual[index] = coef
                override === nothing || push!(stmts,
                    _rk_ast_factor_prior(coef, col, term.options, K,
                        override[1], override[2]))
                override !== nothing && haskey(term.options, :level_values) &&
                    _rk_population_record!(coordinates, paired(term), (; kind=:population_block,
                        declaration=coef, predictor=predictor.name,
                        coefficient=term.addressee, column=col,
                        labels=term.options.labels,
                        level_values=term.options.level_values,
                        reference_level=term.options.coding === :subset ?
                            first(term.options.index_levels) : nothing,
                        coding=term.options.coding,
                        prior=_rk_ast_population_law(override[1], override[2]...)))
            elseif kind === :monotonic && hs_spec === nothing && override !== nothing
                # The monotonic component owns its simplex and coefficient.
                replacements[index] = monotonic!(index, term, override, :mo, paired(term))
            elseif hs_spec === nothing && _rk_ast_population_family(override) &&
                    (kind === :intercept ? predictor.row_source !== nothing :
                        kind === :continuous)
                column = kind === :intercept ?
                    Expr(:call, :ones, nrows) : colactual[index]
                push!(population, (index, get(term.options, :matrix_column, column), override))
            else
                if kind === :monotonic
                    # A horseshoe coefficient scales the owned contrast.
                    refactual[index] = monotonic!(index, term, nothing, :mo, false)
                end
                if hs_spec !== nothing
                    coef = _rk_ast_coef_name(
                        string(predictor.name, "_", term.addressee), taken)
                    coefs[index] = coef
                    ratio = hs_scale isa Symbol ? 1.0 : hs_spec[2] / hs_scale
                    call, locals = _rk_ast_horseshoe_block!(defs, taken, hs_spec[1],
                        hs_tau, ratio)
                    push!(scalar_stmts, Expr(:call, :~, coef, call))
                    _rk_coordinate_record!(coordinates, (; kind=:horseshoe,
                        predictor=predictor.name, coefficient=term.addressee,
                        declaration=coef, locals, global_scale=hs_tau, ratio,
                        logdensity_offset=log(2)))
                else
                    push!(scalar_stmts, scalar_coefficient!(index, term, override))
                end
            end
        end
        # A lone intercept is its scalar coefficient, not a one-column design
        # product.
        if length(population) == 1 &&
                predictor.terms[first(only(population))].kind === :intercept
            index, _, override = only(population)
            pushfirst!(scalar_stmts,
                scalar_coefficient!(index, predictor.terms[index], override))
            empty!(population)
        end
        for term in predictor.terms
            term.kind === :spline || continue
            spline_stmts, locals, draws = _rk_ast_value_spline(defs, term, taken)
            append!(stmts, spline_stmts)
            _rk_hyper_block_record!(coordinates, term.options.id, draws)
            _rk_start_term_record!(coordinates, predictor.name, term, term.options.id, locals)
        end
        for term in predictor.terms
            term.kind === :hsgp || continue
            term = _rk_hsgp_with_level_set(term, level_sets, literal_hsgp_levels)
            hsgp_stmts, locals, fit = _rk_ast_value_hsgp(defs, term, taken, bindings; collection_cell, laws)
            append!(stmts, hsgp_stmts)
            # An HSGP component owns its hyperparameters and basis weights
            # under its id. A grouped or hyper-predicted term (`grouped`) also
            # names its `by` column, levels and sampled block locals, which
            # the NLME view and the Stan transport read; `level_correlation`
            # marks a `cor=` that couples its levels. `spectral` is the local
            # holding the weights' spectral scales (modes, or levels × modes),
            # the value `<declaration>.<spectral>` of the program. `fit` is the
            # fitted value holding the term's automatic interval (`nothing` for
            # a fixed domain or a periodic basis), which adaptive centring reads
            # the basis frequencies from (src/rk_adaptive_centering.jl).
            hyper_plans = get(term.options, :hyper_plans, ())
            _rk_coordinate_record!(coordinates, (; kind=:hsgp,
                declaration=term.options.id, predictor=predictor.name,
                axes=Tuple(term.columns),
                iso=_rk_hsgp_length_axes(term) == 1,
                grouped=locals !== nothing,
                group=get(term.options, :group_column, nothing),
                levels=get(term.options, :group_levels, nothing),
                level_correlation=get(term.options, :level_cor, nothing) !== nothing,
                spectral=isnothing(locals) ? :spectral_scale : locals.spectral,
                fit, locals, hyper_plans))
            rho = isnothing(locals) ? _rk_hsgp_length_carriers(term) : locals.scales.length_scale
            sigma = isnothing(locals) ? :sigma : locals.scales.sd
            _rk_start_term_record!(coordinates, predictor.name, term, term.options.id,
                (; length_scale=any(p -> p.hyper === :length_scale, hyper_plans) ? nothing : rho,
                   sigma=any(p -> p.hyper === :sd, hyper_plans) ? nothing : sigma))
        end
        for term in predictor.terms
            term.kind === :gmrf || continue
            locals = _rk_ast_gmrf!(defs, stmts, taken, bindings, term)
            if term.options.multiresolution !== nothing
                _rk_coordinate_record!(coordinates, (; kind=:gmrf_multiresolution,
                    declaration=term.options.id, predictor=predictor.name,
                    axes=term.options.source, state_axes=term.options.state_axes,
                    multiresolution=term.options.multiresolution, fit=term.options.fit,
                    correlation=term.options.correlation, locals))
            elseif term.options.neighbors === nothing
                _rk_coordinate_record!(coordinates, (; kind=:gmrf,
                    declaration=term.options.id, predictor=predictor.name,
                    axes=term.options.source, state_axes=term.options.state_axes,
                    mesh_inputs=(; term.options.vertices, term.options.cells),
                    correlation=term.options.correlation, locals))
            else
                _rk_coordinate_record!(coordinates, (; kind=:gmrf_footprint,
                    declaration=term.options.id, predictor=predictor.name,
                    axes=term.options.source, state_axes=term.options.state_axes,
                    neighbors=term.options.neighbors, fitted=term.options.fitted,
                    correlation=term.options.correlation, locals))
            end
            _rk_start_term_record!(coordinates, predictor.name, term, term.options.id,
                (; sigma=locals.sigma, spatial_length=locals.spatial_length,
                   temporal_length=locals.temporal_length))
        end
        for term in predictor.terms
            term.kind === :gp || continue
            isempty(term.columns) && error(
                "RK backend: internal: gp predictor `$(predictor.name)` " *
                "feeds no response")
            call, locals, draws = _rk_ast_gp_block!(defs, taken, term; bindings)
            push!(stmts, Expr(:call, :~, term.options.f, call))
            _rk_hyper_block_record!(coordinates, term.options.f, draws)
            _rk_start_term_record!(coordinates, predictor.name, term, term.options.f, locals)
        end
        for term in predictor.terms
            term.kind === :ar || continue
            call, draws = _rk_ast_ar_block!(defs, taken,
                length(plan.columns[only(term.columns)]))
            push!(stmts, Expr(:call, :~, term.options.state, call))
            _rk_hyper_block_record!(coordinates, term.options.state, draws)
        end
        for term in predictor.terms
            term.kind === :me || continue
            options = term.options
            push!(stmts, _rk_ast_plate(options.latent,
                only(term.columns), options.loc, options.scale))
            _rk_start_term_record!(coordinates, predictor.name, term, options.latent,
                (; latent=Symbol("")))
        end
        append!(stmts, scalar_stmts)
        # The population component's value takes the place of the first
        # coefficient it absorbs.
        if !isempty(population)
            # SBBRMI's names: `X_<target>` and `pop_<target>`. A design shared
            # by several predictors is named for its columns and read through
            # one joint block below.
            target = _rk_ast_linked_target(predictor)
            # The component owns each coefficient; its coordinate records name
            # the actual sampled declaration once the shared designs are joined.
            coefficients = map(population) do entry
                term = predictor.terms[first(entry)]
                (; predictor=predictor.name, coefficient=term.addressee, paired=paired(term))
            end
            # Keep the planner's element types when splitting the entries:
            # a literal or a named prior argument uses the same emitter.
            name = _rk_ast_population_component!(defs, stmts, taken,
                _rk_ast_fresh_name(string("pop_", target), taken),
                string("X_", target),
                Any[entry[2] for entry in population],
                _RKPopulationLaw[entry[3] for entry in population],
                designs, coefficients; prior_data)
            replacements[first(first(population))] = name
            # Not `population[2:end]`: see `_rk_callable_signatures`.
            for entry in Iterators.drop(population, 1)
                replacements[first(entry)] = nothing
            end
        end
        affine = _rk_ast_affine(predictor, coefs, colactual, refactual; values, replacements)
        if _rk_rowless_affine(predictor, coefs, affine)
            lone_intercepts[lhs] = affine
            affine = Expr(:call, :fill, affine, Expr(:call, :length, predictor.row_source))
        end
        # A predictor that is one smooth term was drawn under its own name
        # above; it needs no `lhs = lhs`.
        affine === lhs || push!(stmts, Expr(:(=), lhs, affine))
        if predictor.link !== :identity || values && lhs !== predictor.name
            value = _rk_value_link!(bindings, predictor.link, lhs, taken)
            push!(stmts, Expr(:(=), predictor.name, value))
        end
    end
    _rk_ast_join_shared_designs!(defs, stmts, designs, taken, coordinates;
        inactive=plan.inactive)
    _rk_ast_emit_joint_monotonic!(defs, stmts, monotonic_joint.groups, taken, coordinates)
    # Where the sampled scalars stand (`_rk_define_before_use`).
    scalar_statements = Int[]
    for parameter in _brm_statements(plan.parameters)
        if parameter.family === :LKJCovarianceFactor
            K, theta, eta = parameter.args
            scales = _rk_ast_fresh_name(string(parameter.name, "_scales"), taken)
            L = _rk_ast_fresh_name(string(parameter.name, "_L_corr"), taken)
            push!(stmts, Expr(:call, :.~, Expr(:ref, scales, Expr(:call, :(:), 1, K)),
                _rk_ast_dotted(:Exponential, theta)))
            push!(stmts, Expr(:call, :~, L, Expr(:call, :LKJCholesky, K, eta)))
            push!(stmts, Expr(:(=), parameter.name, Expr(:call, :.*, scales, L)))
            _rk_hyper_block_record!(coordinates, scales, ())
            _rk_hyper_block_record!(coordinates, L, ())
        elseif parameter.family === :LKJCholesky
            # A level correlation's factor: its free values share Stan's
            # `cholesky_factor_corr` transform and carry over by name.
            args = map(arg -> _rk_value_expr!(bindings, arg, taken), parameter.args)
            sampled = Expr(:call, :~, parameter.name, Expr(:call, :LKJCholesky, args...))
            push!(stmts, sampled)
            _rk_coordinate_record!(coordinates, (; kind=:lkj_cholesky,
                declaration=parameter.name,
                K=something(parameter.dimension, first(parameter.args))))
        elseif parameter.family === :Horseshoe
            # A scalar Horseshoe is its own statistical block: its standardized
            # draw and scales are `<name>.<local>`. Both scales are normalized
            # halves on RK and unrestricted Cauchy densities on Stan.
            call, locals = _rk_ast_scalar_horseshoe_block!(defs, taken, parameter.args...)
            push!(stmts, Expr(:call, :~, parameter.name, call))
            push!(scalar_statements, length(stmts))
            _rk_coordinate_record!(coordinates, (; kind=:scalar_horseshoe,
                declaration=parameter.name, locals, logdensity_offset=2log(2)))
        elseif _rk_is_family_by(parameter)
            # One declaration by the law each entry's code selects.
            before = length(stmts)
            _rk_ast_family_by!(stmts, bindings, taken, parameter)
            append!(scalar_statements, before+1:length(stmts))
            _rk_coordinate_record!(coordinates, (; kind=:scalar, declaration=parameter.name,
                prior=_rk_family_by_spelled_law(only(parameter.args))))
        else
            sampled = _rk_ast_sampled(parameter)
            push!(stmts, sampled)
            push!(scalar_statements, length(stmts))
            record = (; kind=:scalar, declaration=parameter.name, prior=sampled.args[3])
            # RK's HalfNormal includes log(2). Stan's lower-bounded
            # std_normal uses the unrestricted normal density on its support.
            if any(p -> p.tau === parameter.name, plan.r2d2_priors)
                record = (; record..., logdensity_offset=log(2))
            end
            _rk_coordinate_record!(coordinates, record)
        end
    end
    # Monotonic increment simplexes belong to their monotonic blocks.
    monotonic = Set(term.options.increments for predictor in _brm_statements(plan.predictors)
        for term in predictor.terms if term.kind in (:monotonic, :monotonic_summand))
    for vector_parameter in plan.vector_parameters
        vector_parameter.name in monotonic && continue
        response_index = findfirst(r -> r.threshold_coefs === vector_parameter.name, plan.responses)
        if response_index !== nothing
            response = plan.responses[response_index]
            stages = _rk_threshold_extent(plan.vector_parameters, response.thresholds)
            push!(stmts, Expr(:call, :.~, Expr(:ref, vector_parameter.name,
                Expr(:call, :(:), 1, length(response.threshold_columns)),
                Expr(:call, :(:), 1, stages)),
                _rk_ast_dotted(:Normal, vector_parameter.args...)))
            _rk_coordinate_record!(coordinates, (; kind=:threshold_coefficients,
                declaration=vector_parameter.name, response=response.response,
                terms=Tuple(response.threshold_columns), stages=response.n_levels - 1))
            continue
        end
        vector_parameter.name in owned_vectors && continue
        if _rk_is_family_by(vector_parameter)
            _rk_ast_family_by!(stmts, bindings, taken, only(vector_parameter.args);
                extent=something(vector_parameter.extent, vector_parameter.size))
            _rk_coordinate_record!(coordinates, (; kind=:vector,
                declaration=vector_parameter.name, family=vector_parameter.family,
                gaussian=nothing))
            continue
        end
        stmt = _rk_ast_vector_parameter(vector_parameter)
        stmt === nothing && continue
        # Name the independent Gaussian law's arguments so inference can read
        # and differentiate the authored mean/scale without rebuilding its law.
        gaussian = nothing
        args = if vector_parameter.family === :vector_normal
            vector_parameter.args
        elseif vector_parameter.family === :elementwise
            element = only(vector_parameter.args)
            element.family === :Normal && element.support_override === nothing ? element.args : nothing
        else
            nothing
        end
        if args !== nothing
            mu = _rk_ast_fresh_name(string(vector_parameter.name, "_prior_mean"), taken)
            sigma = _rk_ast_fresh_name(string(vector_parameter.name, "_prior_scale"), taken)
            push!(stmts, Expr(:(=), mu, args[1]), Expr(:(=), sigma, args[2]))
            stmt.args[end] = _rk_ast_dotted(:Normal, mu, sigma)
            gaussian = (; mean=mu, scale=sigma)
        end
        push!(stmts, stmt)
        # This includes the whole-predictor allocation simplexes, which
        # keep their declaration name and transform on both backends.
        _rk_coordinate_record!(coordinates, (; kind=:vector,
            declaration=vector_parameter.name, family=vector_parameter.family, gaussian))
    end
    for assignment in _brm_statements(plan.assignments)
        push!(stmts, Expr(:(=), assignment.name,
            _rk_lower_assignment_expr(assignment.expression, assignment.name)))
    end
    predictor_link = Dict(spec.name => spec.link for spec in _brm_statements(plan.predictors))
    for response in plan.responses
        if response.family === :multinomial
            push!(stmts, _rk_ast_multinomial_response_stmt!(defs, stmts, taken, response, rename))
            continue
        end
        if response.family === :mvnormal_cholesky
            push!(stmts, _rk_ast_joint_response(response, rename))
            continue
        end
        effects_name = nothing
        if response.threshold_coefs !== nothing
            design_name = _rk_ast_fresh_name(string(response.response, "_threshold_X"), taken)
            push!(stmts, Expr(:(=), design_name,
                Expr(:call, :hcat, response.threshold_columns...)))
            effects_name = _rk_ast_fresh_name(string(response.response, "_threshold_effects"), taken)
            push!(stmts, Expr(:(=), effects_name, Expr(:call, :*,
                design_name, response.threshold_coefs)))
        end
        push!(stmts,
            _rk_ast_response_stmt(response, rename, predictor_link,
                fused_heads, effects_name))
    end
    # A linked predictor's response-scale value is read by no response, and
    # stays a graph value a query can ask for by its authored name, as does an
    # `=` assignment no response reads (`_rk_plan_unread_assignments`).
    authored = union(Set(p.name for p in _brm_statements(plan.predictors) if p.link !== :identity),
        (a.name for a in _brm_statements(plan.assignments)))
    values || _rk_offset_scalar_reductions!(defs, stmts, bindings, taken, plan)
    # A program defines each name before its first read, as Julia requires. The
    # emission above goes by kind (blocks, predictors, parameters, assignments,
    # responses), so a definition that a statement above it reads moves up to
    # that statement (`_rk_define_before_use`): the sampled `scale` of a block's
    # scale prior, a Student-t block's `nu`, an R2D2 term's allocation simplex,
    # the assignment that computes a prior's argument. The blocks keep their
    # order and the sampled scalars theirs, so the coordinates keep the order
    # the kinds give them, but for a definition that is no scalar and moves up:
    # the correlation factor of `hsgp(x; by=g, cor=Omega)` comes before the
    # term's coefficients. The statement-wise reductions above keep each
    # statement's place. The value route orders its own statements
    # (`_rk_emit_ast(::_RKValuePlan)`).
    values || (stmts = _rk_ordered_statements(stmts, defs, plan;
        references=_rk_ast_operand_names!, strict=false, leading=scalar_statements))
    emitted = _rk_source_program(defs, Expr(:block, stmts...), bindings, taken;
        laws=something(laws, Dict{Symbol,Any}()))
    # A value plan resolves lone intercepts once its own readers are emitted.
    emitted = values ? emitted : _rk_scalar_lone_intercepts(emitted, lone_intercepts)
    # Linked predictors retain their response-scale authored name. The one
    # identity predictor/data collision is renamed at the explicit site above.
    names = Dict(p.name => get(rename, p.name, p.name) for p in _brm_statements(plan.predictors)
        if p.link === :identity)
    _rk_documented_program(emitted, documentation; names)
end
