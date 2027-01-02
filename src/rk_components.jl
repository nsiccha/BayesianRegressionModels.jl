# Statistical components as self-contained RKPPL submodels. Each component
# allocates its own parameters and returns its post-processed value, the
# shape SBBRMI emits with `popefs`, `ranef_*_draws`, `_sb_mo` and `_sb_hsgp`.
# Data preparation and the combination of component values stay in the main
# block. Single-expression algebra is written inline rather than as a submodel.

const _RK_KERNEL_MACRO = Expr(:., :ReactiveKernels, QuoteNode(Symbol("@kernel")))

# Install one definition per distinct signature and body. Components with
# identical configuration share a definition; a different configuration (or
# a collision with an authored name) receives a fresh name. `doc`
# (`@_rk_definition_doc`) documents a new definition.
function _rk_ast_shared_definition!(definitions, taken, base, arguments, body;
        kernel=false, head=:(=), doc=nothing)
    arguments = collect(Any, arguments)
    for definition in definitions
        definition = _brm_undoc(definition)
        kernel == Meta.isexpr(definition, :macrocall) || continue
        inner = kernel ? last(definition.args) : definition
        Meta.isexpr(inner, head, 2) || continue
        call = first(inner.args)
        Meta.isexpr(call, :call) || continue
        isequal(call.args[2:end], arguments) || continue
        isequal(last(inner.args), body) || continue
        return first(call.args)
    end
    callee = _rk_ast_fresh_name(string(base), taken)
    definition = Expr(head, Expr(:call, callee, arguments...), body)
    kernel && (definition = Expr(:macrocall, _RK_KERNEL_MACRO, LineNumberNode(0), definition))
    push!(definitions, _rk_documented_definition(definition, doc))
    callee
end

_rk_ast_component_body(statements...) = Expr(:block, statements...)

# A component call samples its submodel under `name`; its locals are scoped
# there (`name.beta`, `name.sd`, ...).
_rk_ast_component_call(name, callee, arguments...) =
    Expr(:call, :~, name, Expr(:call, callee, arguments...))

# Caller values in authored priors are explicit component inputs. Otherwise a
# caller named `tau` or `sigma` would be captured by the component's own draw.
# Call heads retain their bindings in the emitted program.
function _rk_ast_component_prior_inputs(priors, occupied)
    reads = Set{Symbol}()
    function collect_reads(value)
        value isa Symbol && push!(reads, value)
        value isa Expr || return
        foreach(collect_reads, last(_rk_ast_value_operands(value)))
    end
    foreach(collect_reads, priors)
    values = sort!(collect(reads); by=string)
    used = union(Set{Symbol}(occupied), reads)
    inputs = Symbol[]
    for j in eachindex(values)
        push!(inputs, _rk_ast_fresh_name("prior_input_$j", used))
    end
    replacements = Dict(zip(values, inputs))
    function replace_reads(value)
        value isa Symbol && return get(replacements, value, value)
        value isa Expr ? _rk_ast_map_operands(replace_reads, value) : value
    end
    map(replace_reads, priors), inputs, values
end

# The sentence a component's docstring adds for those prior inputs.
_rk_prior_inputs_doc(inputs) = isempty(inputs) ? "" : string(" ",
    join(("`$input`" for input in inputs), ", "),
    length(inputs) == 1 ? " is a value" : " are values",
    " the authored priors read, passed in by the caller.")

# Scalar population coefficient families admitted on RKPPL's design-matrix
# route, with their positional argument roles.
const _RK_POPULATION_FAMILIES = (
    Normal=(:loc, :scale), Cauchy=(:loc, :scale), Laplace=(:loc, :scale),
    Logistic=(:loc, :scale), StudentT=(:nu, :loc, :scale), Flat=(),
    Uniform=(:lower, :upper))

_rk_ast_population_family(prior) = prior !== nothing &&
    _rk_population_roles(first(prior)) !== nothing &&
    length(last(prior)) == length(_rk_population_roles(first(prior)))

_rk_population_roles(family::Symbol) = get(_RK_POPULATION_FAMILIES, family, nothing)
function _rk_population_roles(family::Tuple{Symbol,Symbol})
    roles = _rk_population_roles(last(family))
    roles === nothing ? nothing : (roles..., :support_lower, :support_upper)
end
_rk_population_family_name(family::Symbol) = string(family)
_rk_population_family_name(family::Tuple{Symbol,Symbol}) = join(family, "_")
_rk_ast_population_law(family::Symbol, args...) = Expr(:call, family, args...)
function _rk_ast_population_law(family::Tuple{Symbol,Symbol}, args...)
    Expr(:call, first(family), Expr(:call, last(family), args[1:end-2]...), args[end-1:end]...)
end
_rk_ast_population_broadcast(family, args...) =
    _rk_ast_broadcast_law(_rk_ast_population_law(family, args...))

# One argument shared by every coefficient stays scalar; otherwise each
# column states its own value.
function _rk_ast_population_argument(values, data=nothing)
    if data !== nothing
        source = _brm_prior_vector_argument(values, data)
        source !== nothing && return source
    end
    all(isequal(first(values)), values) ? first(values) : Expr(:vect, values...)
end

function _rk_design_matrix_expr(columns)
    operands = _brm_design_operands(columns)
    length(operands) == 1 && first(columns) isa _BRMMatrixColumn &&
        only(operands) isa Symbol && return only(operands)
    Expr(:call, :hcat, operands...)
end

# When a matrix's slopes and the intercept have different laws, draw each
# consecutive family as one scalar or vector, then multiply the combined
# coefficients by the design. Prior parameters travel as component inputs.
function _rk_matrix_mixed_population!(definitions, taken, name, design, columns, priors, data)
    body = Expr(:block)
    parameters, actuals = Symbol[:X], Any[design]
    declarations, coordinates = Symbol[], NamedTuple[]
    start = 1
    while start <= length(priors)
        family = first(priors[start])
        stop = start
        while stop < length(priors) && first(priors[stop + 1]) === family
            stop += 1
        end
        run = start:stop
        block = length(declarations) + 1
        beta = Symbol(:beta_pop_, block)
        push!(declarations, beta)
        roles = _rk_population_roles(family)
        args = Symbol[]
        for (j, role) in enumerate(roles)
            arg = Symbol(role, :_, block)
            push!(args, arg)
            push!(parameters, arg)
            argument = length(run) == 1 ? priors[start][2][j] :
                _rk_ast_population_argument([priors[i][2][j] for i in run], data)
            push!(actuals, argument)
        end
        if length(run) == 1
            push!(body.args, Expr(:call, :~, beta, _rk_ast_population_law(family, args...)))
            push!(coordinates, (; beta, index=()))
        else
            n = Symbol(:ncoef_, block)
            push!(parameters, n)
            operands = _brm_design_operands(view(columns, run))
            whole = columns[start] isa _BRMMatrixColumn && length(operands) == 1 &&
                only(operands) isa Symbol
            push!(actuals, whole ? Expr(:call, :size, only(operands), 2) : length(run))
            push!(body.args, Expr(:call, :.~, Expr(:ref, beta, Expr(:call, :(:), 1, n)),
                _rk_ast_population_broadcast(family, args...)))
            append!(coordinates, [(; beta, index=(j,)) for j in 1:length(run)])
        end
        start = stop + 1
    end
    push!(body.args, Expr(:(=), :beta_pop, Expr(:call, :vcat, declarations...)))
    push!(body.args, :(return X * beta_pop))
    doc = @_rk_definition_doc "Draw each group of coefficients from its prior and return `X * beta_pop`."
    callee = _rk_ast_shared_definition!(definitions, taken, "brm_matrix_population_effects",
        Tuple(parameters), body; doc)
    _rk_ast_component_call(name, callee, actuals...), coordinates
end

"""Population effects over design columns: coefficients allocated inside, `X * beta_pop` returned.

Predictors with identical design columns share one design matrix; `design` is
the base name of a new one. `designs` records each matrix with the component
calls that read it, their priors and their coefficients' coordinate records
(`coefficients`, one `(; predictor, coefficient, paired)` per column), for
`_rk_ast_join_shared_designs!`."""
function _rk_ast_population_component!(definitions, statements, taken, name, design,
        columns, priors, designs, coefficients; prior_data=nothing)
    matrix = _rk_design_matrix_expr(columns)
    shared = findfirst(record -> isequal(last(record.assignment.args), matrix), designs)
    if shared === nothing
        design = _rk_ast_fresh_name(design, taken)
        assignment = Expr(:(=), design, matrix)
        push!(statements, assignment)
        designs[design] = (; columns, assignment, entries=Any[])
    else
        design = shared
    end
    entry(call, mixed, slots=nothing) = push!(designs[design].entries,
        (; name, call, priors, coefficients, mixed, slots))
    product = Expr(:call, :*, :X, :beta_pop)
    families = unique(first.(priors))
    if length(families) > 1 && any(c -> c isa _BRMMatrixColumn, columns)
        call, slots = _rk_matrix_mixed_population!(definitions, taken, name, design, columns, priors, prior_data)
        entry(call, true, slots)
        push!(statements, call)
        return name
    elseif length(families) > 1
        # Coefficients with different prior families keep one statement each,
        # as SBBRMI's configured generic population block does.
        declarations = [Symbol(:beta_pop_, j) for j in eachindex(priors)]
        laws, prior_inputs, prior_values = _rk_ast_component_prior_inputs(
            [_rk_ast_population_law(family, args...) for (family, args) in priors],
            (:X, :beta_pop, declarations...))
        body = Expr(:block)
        for (declaration, law) in zip(declarations, laws)
            push!(body.args, Expr(:call, :~, declaration, law))
        end
        push!(body.args, Expr(:(=), :beta_pop, Expr(:vect, declarations...)))
        push!(body.args, Expr(:return, product))
        doc = @_rk_definition_doc """
            Population-level effects whose coefficients have different prior laws.

            Draws one coefficient per column of the design matrix `X`, each with its
            own prior (`beta_pop_1`, `beta_pop_2`, …), and returns the linear
            predictor `X * beta_pop`.$(_rk_prior_inputs_doc(prior_inputs))"""
        callee = _rk_ast_shared_definition!(definitions, taken,
            "brm_mixed_population_effects", (:X, prior_inputs...), body; doc)
        call = _rk_ast_component_call(name, callee, design, prior_values...)
        entry(call, true)
        push!(statements, call)
        return name
    end
    family = only(families)
    roles = _rk_population_roles(family)
    body = _rk_ast_component_body(
        Expr(:call, :.~, Expr(:ref, :beta_pop, Expr(:call, :(:), 1, :ncoef)),
            _rk_ast_population_broadcast(family, roles...)),
        Expr(:return, product))
    base = family === :Normal ? "brm_population_effects" :
        string("brm_population_effects_", lowercase(_rk_population_family_name(family)))
    law = string(_rk_ast_population_law(family, roles...))
    per_coefficient = isempty(roles) ? "" : string(" Each prior argument (",
        join(("`$role`" for role in roles), ", "),
        ") is one value for all coefficients or a vector with one per coefficient.")
    doc = @_rk_definition_doc """
        Population-level effects: one coefficient per column of the design matrix `X`.

        Draws `beta_pop[1:ncoef] ~ $law` and returns the linear predictor
        `X * beta_pop`. `ncoef` is the number of columns of `X`.$per_coefficient"""
    callee = _rk_ast_shared_definition!(definitions, taken, base, (:X, :ncoef, roles...), body;
        doc)
    arguments = [_rk_ast_population_argument([last(prior)[j] for prior in priors], prior_data)
        for j in eachindex(roles)]
    ncoef = any(c -> c isa _BRMMatrixColumn, columns) ? :(size($design, 2)) : length(columns)
    call = _rk_ast_component_call(name, callee, design, ncoef, arguments...)
    entry(call, false)
    push!(statements, call)
    name
end

"""Class-block population effects: one coefficient per design column and non-reference class.

A concise `y .~ CategoricalLogit.(@brm(formula))` over population terms is one
predictor with a column per non-reference class (`_brm_class_logits`). Its
component draws `beta_pop[1:ncoef, 1:nclass]` and returns `X * beta_pop`, the
response's `CategoricalLogit.(eachrow(...))` logits. `nclass` is a value of the
response's fitted level table, `length(levels) - 1`, so one program serves every
class count. `columns` are the design columns and `priors` their laws, one
`(family, args)` per column; every class of a column shares its law. Coefficients
whose laws have different families are one row declaration each,
`beta_pop_<j>[1:nclass]`. Returns the component's name."""
function _rk_ast_class_population_component!(definitions, statements, taken, coordinates,
        name, design, columns, priors, coefficients, nclass)
    design = _rk_ast_fresh_name(design, taken)
    push!(statements, Expr(:(=), design, _rk_design_matrix_expr(columns)))
    product = Expr(:call, :*, :X, :beta_pop)
    families = unique(first.(priors))
    if length(families) > 1
        declarations = [Symbol(:beta_pop_, j) for j in eachindex(priors)]
        laws, prior_inputs, prior_values = _rk_ast_component_prior_inputs(
            [_rk_ast_population_law(family, args...) for (family, args) in priors],
            (:X, :nclass, :beta_pop, declarations...))
        body = Expr(:block)
        for (declaration, law) in zip(declarations, laws)
            push!(body.args, Expr(:call, :.~,
                Expr(:ref, declaration, Expr(:call, :(:), 1, :nclass)),
                _rk_ast_broadcast_law(law)))
        end
        push!(body.args, Expr(:(=), :beta_pop,
            Expr(:call, :permutedims, Expr(:call, :hcat, declarations...))))
        push!(body.args, Expr(:return, product))
        doc = @_rk_definition_doc """
            Class-block population effects whose coefficients have different prior laws.

            Draws, for each column `j` of the design matrix `X`, one coefficient per
            non-reference class, `beta_pop_<j>[1:nclass]`, with that column's own prior,
            and returns `X * beta_pop`: one linear predictor column per class.$(
            _rk_prior_inputs_doc(prior_inputs))"""
        callee = _rk_ast_shared_definition!(definitions, taken,
            "brm_mixed_class_population_effects", (:X, :nclass, prior_inputs...), body; doc)
        push!(statements, _rk_ast_component_call(name, callee, design, nclass,
            prior_values...))
        for (j, c) in enumerate(coefficients), t in 1:c.nclass
            _rk_coordinate_record!(coordinates, (; kind=:class_population,
                declaration=Symbol(name, ".beta_pop_", j), index=(t,),
                predictor=c.predictor, coefficient=c.coefficient, class=t + 1,
                response=c.response, prior=_rk_ast_population_law(priors[j][1], priors[j][2]...)))
        end
        return name
    end
    family = only(families)
    roles = _rk_population_roles(family)
    arguments = [_rk_ast_population_argument([last(prior)[r] for prior in priors])
        for r in eachindex(roles)]
    # A per-column argument has every class of its column: RKPPL takes one
    # argument value per array element, or one shared value.
    laws = map(roles, arguments) do role, argument
        Meta.isexpr(argument, :vect) ? Expr(:call, :repeat, role, 1, :nclass) : role
    end
    body = _rk_ast_component_body(
        Expr(:call, :.~, Expr(:ref, :beta_pop, Expr(:call, :(:), 1, :ncoef),
                Expr(:call, :(:), 1, :nclass)),
            _rk_ast_population_broadcast(family, laws...)),
        Expr(:return, product))
    base = family === :Normal ? "brm_class_population_effects" :
        string("brm_class_population_effects_", lowercase(_rk_population_family_name(family)))
    law = string(_rk_ast_population_law(family, roles...))
    per_coefficient = isempty(roles) ? "" : string(" Each prior argument (",
        join(("`$role`" for role in roles), ", "),
        ") is one value for all coefficients or a vector with one per design column, ",
        "shared by that column's classes.")
    doc = @_rk_definition_doc """
        Class-block population effects: one coefficient per design column and non-reference class.

        Draws `beta_pop[1:ncoef, 1:nclass] ~ $law` and returns `X * beta_pop`, one
        linear predictor column per non-reference class. `ncoef` is the number of
        columns of `X`.$per_coefficient"""
    callee = _rk_ast_shared_definition!(definitions, taken, base,
        (:X, :ncoef, :nclass, roles...), body; doc)
    push!(statements, _rk_ast_component_call(name, callee, design, length(columns),
        nclass, arguments...))
    for (j, c) in enumerate(coefficients), t in 1:c.nclass
        _rk_coordinate_record!(coordinates, (; kind=:class_population,
            declaration=Symbol(name, ".beta_pop"), index=(j, t),
            predictor=c.predictor, coefficient=c.coefficient, class=t + 1,
            response=c.response, prior=_rk_ast_population_law(priors[j][1], priors[j][2]...)))
    end
    name
end

# A population component's coefficient records: `<name>.beta_pop` indexed by
# column, or one `<name>.beta_pop_<j>` declaration per column for mixed families.
# Each carries the law its column was given.
_rk_ast_population_prior(entry, j) =
    _rk_ast_population_law(first(entry.priors[j]), last(entry.priors[j])...)

function _rk_ast_population_records!(coordinates, entry)
    for (j, c) in enumerate(entry.coefficients)
        slot = entry.slots !== nothing ? entry.slots[j] :
            entry.mixed ? (; beta=Symbol(:beta_pop_, j), index=()) : (; beta=:beta_pop, index=(j,))
        _rk_population_record!(coordinates, c.paired, (; kind=:population,
            declaration=Symbol(entry.name, ".", slot.beta), index=slot.index,
            predictor=c.predictor, coefficient=c.coefficient,
            prior=_rk_ast_population_prior(entry, j)))
    end
end

# A prior argument of a joint population block: one value shared by every
# coefficient of every predictor, or a coefficients x predictors literal matrix
# (`hcat` of one column per predictor). `nothing` when a value is not a literal.
function _rk_ast_joint_population_argument(values::AbstractMatrix)
    all(isequal(first(values)), values) && return first(values)
    all(v -> v isa Real, values) || return nothing
    Expr(:call, :hcat, (Expr(:vect, values[:, t]...) for t in axes(values, 2))...)
end

# A design column's part of a shared matrix name: the intercept's column of
# ones is `Intercept`, as its coefficient is.
_rk_ast_design_label(column::Symbol) = string(column)
_rk_ast_design_label(column::_BRMMatrixColumn) = string(_brm_matrix_label(column))
function _rk_ast_design_label(column::Expr)
    Meta.isexpr(column, :call) && first(column.args) === :ones && return "Intercept"
    error("RK backend: internal: design column `$column` has no name")
end

# A design matrix read by one predictor keeps that predictor's name and its
# own population component. One read by several belongs to none of them: it is
# named for its columns, and the predictors' coefficients become one joint
# block over it (user decision `1pj2p5j`): `pop_<columns>` owns a coefficients
# x predictors matrix `beta_pop`, computes `X * beta_pop` once, and each
# predictor reads its column, `pop_<target> = pop_<columns>[:, t]`. Its
# coordinates are `pop_<columns>.beta_pop.<j>.<t>`. The recorded statements are
# this emission's own, not yet published.
function _rk_ast_join_shared_designs!(definitions, statements, designs, taken, coordinates;
        inactive=Set{Symbol}())
    active(entry) = !(first(entry.coefficients).predictor in inactive)
    for design in sort!(collect(keys(designs)); by=string)
        record = designs[design]
        entries = record.entries
        if length(entries) == 1
            _rk_ast_population_records!(coordinates, only(entries))
            continue
        end
        labels = map(_rk_ast_design_label, record.columns)
        shared = _rk_ast_fresh_name(join(("X", labels...), "_"), taken)
        record.assignment.args[1] = shared
        renames = Dict(design => shared)
        for entry in entries
            entry.call.args[3] = _rk_rename_symbols(entry.call.args[3], renames)
        end
        # One joint block per role (`_rk_split_predictors`): a block over
        # fitted and unfitted predictors would be fitted whole.
        for joined in (filter(active, entries), filter(!active, entries))
            length(joined) > 1 && _rk_ast_joint_population!(definitions, statements, taken,
                coordinates, shared, labels, joined) && continue
            foreach(entry -> _rk_ast_population_records!(coordinates, entry), joined)
        end
    end
    designs
end

# The joint block of `_rk_ast_join_shared_designs!`. Its coefficients share one
# prior family, whose arguments may differ per coefficient and predictor. When
# they need families or argument values a two-axis declaration cannot state
# (mixed families, non-literal varying arguments, per-element `Uniform`
# bounds), the predictors keep their own components and return `false`.
function _rk_ast_joint_population!(definitions, statements, taken, coordinates,
        design, labels, entries)
    any(entry -> entry.mixed, entries) && return false
    families = unique(first(prior) for entry in entries for prior in entry.priors)
    length(families) == 1 || return false
    family = only(families)
    roles = _rk_population_roles(family)
    ncoef, ntargets = length(first(entries).priors), length(entries)
    arguments = map(eachindex(roles)) do r
        _rk_ast_joint_population_argument(
            [last(entry.priors[j])[r] for j in 1:ncoef, entry in entries])
    end
    any(isnothing, arguments) && return false
    family === :Uniform && any(a -> a isa Expr, arguments) && return false
    body = _rk_ast_component_body(
        Expr(:call, :.~, Expr(:ref, :beta_pop, Expr(:call, :(:), 1, :ncoef),
                Expr(:call, :(:), 1, :ntargets)),
            _rk_ast_population_broadcast(family, roles...)),
        Expr(:return, Expr(:call, :*, :X, :beta_pop)))
    base = family === :Normal ? "brm_joint_population_effects" :
        string("brm_joint_population_effects_", lowercase(_rk_population_family_name(family)))
    doc = @_rk_definition_doc """
        Population-level effects of several predictors that share one design matrix `X`.

        Draws one coefficient per column of `X` and predictor,
        `beta_pop[1:ncoef, 1:ntargets] ~ $(_rk_ast_population_law(family, roles...))`, and returns the
        linear predictors `X * beta_pop`, one column per predictor."""
    callee = _rk_ast_shared_definition!(definitions, taken, base,
        (:X, :ncoef, :ntargets, roles...), body; doc)
    joint = _rk_ast_fresh_name(join(("pop", labels...), "_"), taken)
    first_call = findfirst(s -> s === first(entries).call, statements)
    insert!(statements, first_call,
        _rk_ast_component_call(joint, callee, design, ncoef, ntargets, arguments...))
    for (t, entry) in enumerate(entries)
        entry.call.head = :(=)
        entry.call.args = Any[entry.name, Expr(:ref, joint, :(:), t)]
        for (j, c) in enumerate(entry.coefficients)
            _rk_population_record!(coordinates, c.paired, (; kind=:population,
                declaration=Symbol(joint, ".beta_pop"), index=(j, t),
                predictor=c.predictor, coefficient=c.coefficient,
                prior=_rk_ast_population_prior(entry, j)))
        end
    end
    true
end

# The simplex determines the column a monotonic coefficient multiplies.
# Compute its sample SD over the fitted rows, using one weight per level so
# replay needs neither those rows nor a rows-by-predictors matrix.
function _rk_ast_monotonic_sd!(statements, values, suffix="")
    center = Symbol("contrast_mean", suffix)
    sd = Symbol("contrast_sd", suffix)
    push!(statements, :($center = sum(frequencies .* $values) / nfit))
    push!(statements, :($sd = sqrt(sum(frequencies .* (($values .- $center) .^ 2)) / (nfit - 1))))
    sd
end

# A monotonic effect owns its increment simplex and, when it has one, its
# coefficient. A coefficient-free term returns only its contrast.
function _rk_ast_monotonic_component!(definitions, statements, taken, name, index,
        alpha, prior; frequencies=nothing)
    contrast = :(cumsum(vcat(0.0, simplex_incr))[c])
    simplex = Expr(:call, :~, :simplex_incr, Expr(:call, :Dirichlet, :alpha))
    if prior === nothing
        body = _rk_ast_component_body(simplex, Expr(:return, contrast))
        doc = @_rk_definition_doc """
            A monotonic effect's contrast of the ordinal codes `c` (`mo(x)` without a coefficient).

            Draws the increments `simplex_incr ~ Dirichlet(alpha)` and returns
            `cumsum(vcat(0.0, simplex_incr))[c]`, which rises from 0 at the lowest level to 1
            at the highest."""
        callee = _rk_ast_shared_definition!(definitions, taken,
            "brm_monotonic_value", (:c, :alpha), body; doc)
        push!(statements, _rk_ast_component_call(name, callee, index, _rk_ast_alpha(alpha)))
        return name
    end
    family, args = prior
    if frequencies !== nothing
        setup = Expr[simplex, :(contrast = cumsum(vcat(0.0, simplex_incr))),
            :(nfit = sum(frequencies))]
        sd = _rk_ast_monotonic_sd!(setup, :contrast)
        body = _rk_ast_component_body(setup..., :(beta ~ Normal(0.0, scale / $sd)),
            :(return beta .* contrast[c]))
        doc = @_rk_definition_doc """
            A monotonic effect sharing an R2D2 budget.

            The coefficient's scale is its allocated scale divided by the sample
            standard deviation of this draw's contrast on the training rows."""
        callee = _rk_ast_shared_definition!(definitions, taken,
            "brm_monotonic_r2d2", (:c, :alpha, :frequencies, :scale), body; doc)
        push!(statements, _rk_ast_component_call(name, callee, index,
            _rk_ast_alpha(alpha), frequencies, last(args)))
        return name
    end
    roles = _rk_population_roles(family) !== nothing &&
        length(_rk_population_roles(family)) == length(args) ?
        _rk_population_roles(family) :
        Tuple(Symbol(:arg_, j) for j in eachindex(args))
    body = _rk_ast_component_body(simplex,
        Expr(:call, :~, :beta, _rk_ast_population_law(family, roles...)),
        Expr(:return, Expr(:call, :.*, :beta, contrast)))
    base = family === :Normal ? "brm_monotonic_effect" :
        string("brm_monotonic_effect_", lowercase(_rk_population_family_name(family)))
    doc = @_rk_definition_doc """
        A monotonic effect of the ordinal codes `c` (`mo(x)`).

        Draws the increments `simplex_incr ~ Dirichlet(alpha)` and the coefficient
        `beta ~ $(_rk_ast_population_law(family, roles...))`, and returns
        `beta .* cumsum(vcat(0.0, simplex_incr))[c]`: the effect rises monotonically from 0
        at the lowest level to `beta` at the highest."""
    callee = _rk_ast_shared_definition!(definitions, taken, base, (:c, :alpha, roles...), body;
        doc)
    push!(statements, _rk_ast_component_call(name, callee, index,
        _rk_ast_alpha(alpha), args...))
    name
end
# A concentration as the program reads it: a generated input's name, or a literal.
_rk_ast_alpha(alpha::AbstractVector) = Expr(:vect, alpha...)
_rk_ast_alpha(alpha) = alpha

# Several predictors' monotonic effects of one column, as one component: one
# increment simplex per predictor (the columns of `simplex_incr`), one
# cumulative table, and the coefficients `beta` when the effects have them.
# The predictors gather their columns directly by the codes. Returns the call
# statement and, per predictor,
# its coefficient's `(declaration, index)` or `nothing`. One shared prior
# family broadcasts over `beta[1:ntargets]`; mixed families give one
# statement per predictor. A shared Dirichlet concentration is one vector;
# per-predictor concentrations are the columns of an increments x predictors
# matrix (`Dirichlet.(eachcol(alpha))`).
function _rk_ast_joint_monotonic_component!(definitions, taken, name, alphas, priors;
        spelled=nothing, nincr=length(first(alphas)), frequencies=fill(nothing, length(priors)))
    ntargets = length(priors)
    shared = all(isequal(first(alphas)), alphas)
    law = shared ? Expr(:call, :Dirichlet, :alpha) :
        Expr(:., :Dirichlet, Expr(:tuple, Expr(:call, :eachcol, :alpha)))
    simplex = Expr(:call, :.~, Expr(:call, :eachcol, Expr(:ref, :simplex_incr,
            Expr(:call, :(:), 1, :nincr), Expr(:call, :(:), 1, :ntargets))), law)
    table = :(cumsum(vcat(zeros(1, ntargets), simplex_incr); dims=1))
    # `spelled` names each predictor's concentration input; the columns of their
    # `hcat` are the per-predictor concentrations.
    alpha = spelled !== nothing ? (shared ? first(spelled) : Expr(:call, :hcat, spelled...)) :
        shared ? Expr(:vect, first(alphas)...) :
        Expr(:vcat, (Expr(:row, (alphas[t][i] for t in 1:ntargets)...)
            for i in eachindex(first(alphas)))...)
    suffix = shared ? "" : "_by_column"
    inputs = (alpha, nincr, ntargets)
    increments = string("Draws each predictor's increments, the columns of `simplex_incr[1:nincr, 1:ntargets]`, ",
        shared ? "from `Dirichlet(alpha)`" : "from the Dirichlet of its own concentration, a column of `alpha`")
    if all(isnothing, priors)
        body = _rk_ast_component_body(simplex, Expr(:return, table))
        doc = @_rk_definition_doc """
            The monotonic contrasts of one ordinal column in `ntargets` predictors, as one table.

            $increments, and returns the levels-by-predictors table
            `cumsum(vcat(zeros(1, ntargets), simplex_incr); dims = 1)`, which each predictor
            reads at the codes."""
        callee = _rk_ast_shared_definition!(definitions, taken,
            "brm_joint_monotonic_values" * suffix, (:alpha, :nincr, :ntargets), body; doc)
        return _rk_ast_component_call(name, callee, inputs...), fill(nothing, ntargets)
    end
    any(isnothing, priors) && error("RK backend: internal: joint monotonic block " *
        "`$name` mixes effects with and without a coefficient")
    families = unique(first.(priors))
    # Return the tiny levels × predictors table. Each predictor gathers only
    # its own column, avoiding an observations × predictors materialization.
    setup = Expr[simplex]
    parameters = (:alpha, :nincr, :ntargets)
    allocated = findall(!isnothing, frequencies)
    sds = Any[1.0 for _ in priors]
    if !isempty(allocated)
        # All columns code the same data. Only the allocated coefficients
        # divide their scales by the SDs of their respective contrasts.
        inputs = (inputs..., only(unique(frequencies[allocated])))
        parameters = (parameters..., :frequencies)
        push!(setup, :(contrast = $table), :(nfit = sum(frequencies)))
        table = :contrast
        for t in allocated
            sds[t] = _rk_ast_monotonic_sd!(setup, :(contrast[:, $t]), "_$t")
        end
        increments *= ". For each R2D2 coefficient, divides its allocated scale by " *
            "the sample standard deviation of its contrast on the training rows"
    end
    scaled_table = :($table .* beta')
    effect = Expr(:return, scaled_table)
    if length(families) == 1
        family = only(families)
        roles = _rk_population_roles(family) !== nothing &&
            length(_rk_population_roles(family)) == length(last(first(priors))) ?
            _rk_population_roles(family) :
            Tuple(Symbol(:arg_, j) for j in eachindex(last(first(priors))))
        law_args = isempty(allocated) ? roles : (:loc, :(scale ./ $(Expr(:vect, sds...))))
        body = _rk_ast_component_body(setup...,
            Expr(:call, :.~, Expr(:ref, :beta, Expr(:call, :(:), 1, :ntargets)),
                _rk_ast_population_broadcast(family, law_args...)),
            effect)
        base = (family === :Normal ? "brm_joint_monotonic_effects" :
            string("brm_joint_monotonic_effects_", lowercase(_rk_population_family_name(family)))) * suffix
        doc = @_rk_definition_doc """
            The monotonic effects of one ordinal column in `ntargets` predictors, as one table.

            $increments, and one coefficient per predictor,
            `beta[1:ntargets] ~ $(_rk_ast_population_law(family, law_args...))`. Returns the levels-by-predictors
            table of cumulative increments scaled by `beta`, which each predictor reads at the codes."""
        callee = _rk_ast_shared_definition!(definitions, taken, base,
            (parameters..., roles...), body; doc)
        arguments = [_rk_ast_population_argument([last(prior)[j] for prior in priors])
            for j in eachindex(roles)]
        betas = [(Symbol(name, ".beta"), (t,)) for t in 1:ntargets]
        return _rk_ast_component_call(name, callee, inputs..., arguments...), betas
    end
    # Coefficients with different prior families keep one statement each.
    coefficients = [Symbol(:beta_, t) for t in 1:ntargets]
    laws, prior_inputs, prior_values = _rk_ast_component_prior_inputs(
        [_rk_ast_population_law(family, args...) for (family, args) in priors],
        (parameters..., :simplex_incr, :beta, coefficients...))
    for t in allocated
        laws[t] = :(Normal(0.0, $(last(laws[t].args)) / $(sds[t])))
    end
    body = _rk_ast_component_body(setup...,
        (Expr(:call, :~, coefficient, law)
            for (coefficient, law) in zip(coefficients, laws))...,
        Expr(:(=), :beta, Expr(:vect, coefficients...)),
        effect)
    doc = @_rk_definition_doc """
        The monotonic effects of one ordinal column in `ntargets` predictors whose coefficients
        have different prior laws, as one table.

        $increments, and each predictor's coefficient from its own prior
        (`beta_1`, `beta_2`, …). Returns the levels-by-predictors table of cumulative
        increments scaled by `beta`, which each predictor reads at the codes.$(
        _rk_prior_inputs_doc(prior_inputs))"""
    callee = _rk_ast_shared_definition!(definitions, taken,
        "brm_joint_monotonic_mixed_effects" * suffix,
        (parameters..., prior_inputs...), body; doc)
    betas = [(Symbol(name, ".", coefficient), ()) for coefficient in coefficients]
    _rk_ast_component_call(name, callee, inputs..., prior_values...), betas
end

# One shared positive prior broadcasts over the margins; distinct priors are
# stated per margin and collected into the same `tau` vector. A known scale
# (`sd(...) = value`) arrives as the name of its input and enters `tau` as that
# value; only a law is sampled.
function _rk_ast_group_scales(priors, index; per_margin=false)
    held(prior) = prior isa Union{Real,Symbol}
    if !per_margin && all(isequal(first(priors)), priors) && !held(first(priors))
        prior = first(priors)
        return Expr[Expr(:call, :.~, Expr(:ref, :tau, index),
            _rk_ast_dotted(prior.args[1], prior.args[2:end]...))]
    end
    scales = Any[held(prior) ? prior : Symbol(:tau_, j) for (j, prior) in pairs(priors)]
    statements = Expr[Expr(:call, :~, scale, prior)
                      for (scale, prior) in zip(scales, priors) if !held(prior)]
    push!(statements, Expr(:(=), :tau, Expr(:vect, scales...)))
    statements
end

# Both the fitted program and a new population use this declaration.
_rk_ast_standard_normal(site, axes...) =
    Expr(:call, :.~, Expr(:ref, site, axes...), _rk_ast_dotted(:Normal, 0, 1))

# Group-level effects allocate their scales, correlation factor and
# standardized draws, and return the non-centered levels-by-margins matrix.
# `priors` holds one positive prior per margin; with `scale_value` the scales
# are instead a supplied value (shared R2D2M2 budgets). A Student-t block
# (`nu`, a constant or graph value) also draws one mixing weight per level,
# `w ~ InverseGamma(nu/2, nu/2)`, and scales that level's row by `sqrt(w)`:
# the same scale mixture as StanBlocks' `_sb_student_t_ranef`.
# Rows are level positions, one per level of `g`: callers gather them with
# positions computed from the data (`b[g_level, k]`), which a `levels(g)` axis
# would instead read as labels.
#
# With a law registry (`laws`, `_rk_record_law!`), a block is stated as its law,
# `b[rows, 1:1] .~ Normal.(0, tau[1])` or
# `eachrow(b[rows, 1:K]) .~ MvNormalCholesky(zeros(K), tau .* L)`, whether its
# scales and correlation factor are sampled or inputs, and its standard
# non-centred overlay (`z[rows, …] .~ Normal.(0, 1)`, then `b = z .* tau[1]`
# or `b = z * transpose(tau .* L)`) is recorded for the backend to merge in:
# the same coordinates `<name>.z` and density as the non-centred body. A
# one-margin Student-t block's law is `b[rows, 1:1] .~ StudentT.(nu, 0, tau[1])`,
# and its overlay is the scale mixture of the non-centred body: `z`, then
# `w[rows] .~ InverseGamma.(nu / 2, nu / 2)` and `b = sqrt.(w) .* (z .* tau[1])`.
# A correlated Student-t block's law (law era 4) is
# `eachrow(b[rows, 1:K]) .~ MvTDistCholesky(nu, zeros(K), tau .* L)`, and its
# overlay is the same scale mixture with the correlated product:
# `b = sqrt.(w) .* (z * transpose(tau .* L))`. A law era before a block kind's
# (`_rk_states_law`) and a collection cell's block keep the non-centred body.
function _rk_ast_group_component!(definitions, statements, taken, name, group, K, eta,
        priors; scale_value=nothing, nu=nothing, L_value=nothing, dimension=K,
        fitted_levels=false, per_margin=false, laws=nothing)
    base = string(scale_value === nothing ? "brm_" : "brm_scaled_",
        nu === nothing ? "" : "student_t_",
        L_value === nothing ? "" : "known_cor_",
        K > 1 ? "correlated_group_effects" : "group_effects")
    law = _rk_states_law(laws, base)
    priors, prior_inputs, prior_values = _rk_ast_component_prior_inputs(priors,
        (:g, :K, :eta, :tau, :scales, :L, :z, :w, :nu, :mixing_shape, (law ? (:b,) : ())...,
            (Symbol(:tau_, j) for j in 1:K)...))
    index = K > 1 ? Expr(:call, :(:), 1, :K) : Expr(:call, :(:), 1, 1)
    # A collection cell receives its precomputed level table. Its coefficient
    # rows use the length of that table directly, including on frozen replay.
    rows = fitted_levels ? :(1:length(g)) : :(1:length(levels(g)))
    body = Expr(:block)
    if scale_value === nothing
        append!(body.args, _rk_ast_group_scales(priors, index; per_margin))
    else
        # Expose supplied scales as `<block>.tau`, matching the port that
        # sampled- and known-scale blocks define.
        push!(body.args, Expr(:(=), :tau, :scales))
    end
    # `L_value`: a known correlation's constant Cholesky factor (`cor(:, ID) = R`).
    K > 1 && L_value === nothing &&
        push!(body.args, Expr(:call, :~, :L, Expr(:call, :LKJCholesky, :K, :eta)))
    standardized = Any[_rk_ast_standard_normal(:z, rows, index)]
    value = K > 1 ?
        Expr(:call, :*, :z, Expr(:call, :transpose, Expr(:call, :.*, :tau, :L))) :
        Expr(:call, :.*, :z, Expr(:ref, :tau, 1))
    if nu !== nothing
        half = Expr(:call, :/, :nu, 2)
        if fitted_levels && !_rk_legacy_collection_replay()
            push!(body.args, Expr(:(=), :mixing_shape, half))
            half = :mixing_shape
        end
        push!(standardized, Expr(:call, :.~, Expr(:ref, :w, rows),
            _rk_ast_dotted(:InverseGamma, half, half)))
        value = Expr(:call, :.*, _rk_ast_dotted(:sqrt, :w), value)
    end
    if law
        push!(body.args, K > 1 ?
            Expr(:call, :.~, Expr(:call, :eachrow, Expr(:ref, :b, rows, index)), nu === nothing ?
                Expr(:call, :MvNormalCholesky, Expr(:call, :zeros, :K),
                    Expr(:call, :.*, :tau, :L)) :
                Expr(:call, :MvTDistCholesky, :nu, Expr(:call, :zeros, :K),
                    Expr(:call, :.*, :tau, :L))) :
            Expr(:call, :.~, Expr(:ref, :b, rows, index), nu === nothing ?
                _rk_ast_dotted(:Normal, 0, Expr(:ref, :tau, 1)) :
                _rk_ast_dotted(:StudentT, :nu, 0, Expr(:ref, :tau, 1))))
        overlay = Any[standardized..., Expr(:(=), :b, value)]
        value = :b
    else
        append!(body.args, standardized)
    end
    push!(body.args, Expr(:return, value))
    arguments = Any[:g]
    K > 1 && push!(arguments, :K, :eta)
    scale_value === nothing || push!(arguments, :scales)
    L_value === nothing || push!(arguments, :L)
    nu === nothing || push!(arguments, :nu)
    append!(arguments, prior_inputs)
    scales = scale_value === nothing ?
        (K > 1 ? "the scales `tau[1:K]` (drawn from their priors)" :
            "the scale `tau[1]` (drawn from its prior)") :
        "the scales `tau = scales` (an input)"
    correlation = K == 1 ? "" : L_value === nothing ?
        ", the Cholesky factor of the margins' correlation `L ~ LKJCholesky(K, eta)`" :
        ", the Cholesky factor `L` of a known correlation (an input)"
    levels = K > 1 ? "`z * transpose(tau .* L)`" : "`z .* tau[1]`"
    mixing = nu === nothing ? "" : string(" Each level also draws a Student-t mixing ",
        "weight `w ~ InverseGamma(nu / 2, nu / 2)` and its row is scaled by `sqrt(w)`.")
    entries = K > 1 ? (nu === nothing ?
            "each row `b[j, :] ~ MvNormal(0, Diagonal(tau) * L * L' * Diagonal(tau))`" :
            string("each row `b[j, :] ~ MvTDist(nu, 0, Diagonal(tau) * L * L' * Diagonal(tau))`, ",
                "multivariate Student-t with `nu` degrees of freedom")) :
        nu === nothing ? "each entry `b[j, 1] ~ Normal(0, tau[1])`" :
        "each entry `b[j, 1] ~ StudentT(nu, 0, tau[1])`, Student-t with `nu` degrees of freedom"
    # The Gaussian blocks' text is the one BRM 0.2.451 printed.
    sampled = nu === nothing ?
        string("non-centred,\n`b = ", K > 1 ? "z * transpose(tau .* L)" : "z .* tau[1]",
            "` from standardized effects\n`z[1:length(levels(g)), 1:", K > 1 ? "K" : "1",
            "] ~ Normal(0, 1)`") :
        string("as a scale mixture,\n`b = sqrt.(w) .* (",
            K > 1 ? "z * transpose(tau .* L)" : "z .* tau[1]",
            ")` from standardized effects\n`z[1:length(levels(g)), 1:", K > 1 ? "K" : "1",
            "] ~ Normal(0, 1)` and one mixing weight per level,\n",
            "`w[1:length(levels(g))] ~ InverseGamma(nu / 2, nu / 2)`")
    doc = law ? @_rk_definition_doc("""
        Group-level (varying) effects of grouping `g`$(K > 1 ? ", `K` correlated margins per level" : "").

        The level-by-margin matrix `b`, one row per level of `g` in order, from
        $scales$correlation: $entries. RKBRMI samples it $sampled, a reparametrization it merges in after
        the model is written.$(_rk_prior_inputs_doc(prior_inputs))""") :
        @_rk_definition_doc """
        Group-level (varying) effects of grouping `g`$(K > 1 ? ", `K` correlated margins per level" : "").

        Non-centered, from $scales$correlation and standardized effects
        `z[$(fitted_levels ? "1:length(g)" : "1:length(levels(g))"), 1:$(K > 1 ? "K" : "1")] ~ Normal(0, 1)`. Returns the
        level-by-margin matrix $levels, one row per level of `g` in order.$mixing$(_rk_prior_inputs_doc(prior_inputs))"""
    callee = _rk_ast_shared_definition!(definitions, taken, base, arguments, body; doc)
    law && _rk_record_law!(laws, callee, overlay)
    values = Any[group]
    K > 1 && push!(values, dimension, eta)
    scale_value === nothing || push!(values, scale_value)
    L_value === nothing || push!(values, L_value)
    nu === nothing || push!(values, nu)
    append!(values, prior_values)
    push!(statements, _rk_ast_component_call(name, callee, values...))
    name
end

# The remaining margins of a shared `|ID|` block whose other `a` margins the
# block `active` states (`_RKRanefBucket.completes`): `m` margins, drawn given
# that block so that all `K = a + m` have the whole block's law,
# `LKJCholesky(K, eta)` with each margin's own scale. Row `j = a + r` of the
# whole block's Cholesky factor is `[sqrt(y) * u / norm(u), sqrt(1 - y)]`, with a
# squared radius `y ~ Beta((j - 1) / 2, eta + (K - j) / 2)` and a direction `u`
# uniform on the sphere (a normalized standard normal vector), independently of
# the rows above it (the onion construction of Lewandowski, Kurowicka and Joe
# 2009, as SBBRMI's completion, src/sb_marginal_ranef.jl). A level's effect on
# margin `j` is then `tau[r]` times that row applied to the level's standardized
# values: those of the stated block, recovered from its effects, scales and
# factor (the names every parametrization of that block has), then this
# component's own draws of the margins before `j`, and a new one.
#
# Nothing but the block's remaining predictors reads this component, so RKPPL
# draws it after the fit when no likelihood term reads them, and samples it
# when one does.
function _rk_ast_group_completion!(definitions, statements, taken, name, group, active,
        a, m, eta, priors; fitted_levels=false)
    K = a + m
    radius(r) = Symbol(:radius_, r)
    direction(r) = Symbol(:direction_, r)
    column(r) = Symbol(:column_, r)
    priors, prior_inputs, prior_values = _rk_ast_component_prior_inputs(priors,
        (:g, :b, :scale, :factor, :eta, :tau, :standardized, :innovation,
            (Symbol(stem, r) for stem in (:tau_, :radius_, :direction_, :column_) for r in 1:m)...))
    index = Expr(:call, :(:), 1, m)
    rows = fitted_levels ? :(1:length(g)) : :(1:length(levels(g)))
    body = Expr(:block)
    append!(body.args, _rk_ast_group_scales(priors, index))
    for r in 1:m
        j = a + r
        push!(body.args, Expr(:call, :~, radius(r), Expr(:call, :Beta, (j - 1) / 2,
            j == K ? :eta : Expr(:call, :+, :eta, (K - j) / 2))))
        push!(body.args, Expr(:call, :.~, Expr(:ref, direction(r), Expr(:call, :(:), 1, j - 1)),
            _rk_ast_dotted(:Normal, 0, 1)))
    end
    push!(body.args, Expr(:call, :.~, Expr(:ref, :innovation, rows, index),
        _rk_ast_dotted(:Normal, 0, 1)))
    push!(body.args, Expr(:(=), :standardized, a == 1 ? :(b ./ scale[1]) : :((b ./ transpose(scale)) / transpose(factor))))
    for r in 1:m
        j = a + r
        along = r == 1 ? :(standardized * $(direction(r))) :
            :(standardized * $(direction(r))[1:$a])
        for q in 1:r-1
            along = :($along .+ innovation[:, $q] .* $(direction(r))[$(a + q)])
        end
        push!(body.args, :($(column(r)) = tau[$r] .* (
            sqrt($(radius(r)) / sum(abs2, $(direction(r)))) .* ($along) .+
            sqrt(1 - $(radius(r))) .* innovation[:, $r])))
    end
    push!(body.args, Expr(:return, Expr(:call, :hcat, (column(r) for r in 1:m)...)))
    arguments = Any[:g, :b, :scale]
    a > 1 && push!(arguments, :factor)
    push!(arguments, :eta)
    append!(arguments, prior_inputs)
    stated = a == 1 ? "margin `b` (its effects, with scale `scale[1]`)" :
        "`$a` margins `b` (their effects, with scales `scale` and correlation factor `factor`)"
    doc = @_rk_definition_doc """
        The remaining $(m == 1 ? "margin" : "`$m` margins") of a block of group-level effects of grouping `g` whose other
        $stated are stated apart.

        All `$K` margins together are one block of correlated effects, with the Cholesky
        factor of their correlation distributed as `LKJCholesky($K, eta)`. Row `j` of that
        factor, for the remaining margin `j - $a`, is `[sqrt(y) * u / norm(u), sqrt(1 - y)]`
        with squared radius `y = radius_<j - $a> ~ Beta((j - 1) / 2, eta + ($K - j) / 2)`
        and direction `u = direction_<j - $a>[1:j - 1] ~ Normal(0, 1)`. A level's effect on
        that margin is its scale `tau[j - $a]` (drawn from its prior) times that row applied
        to the level's standardized values: `standardized`, those of the stated margins,
        then `innovation[1:length(levels(g)), 1:$m] ~ Normal(0, 1)`, one new value per
        remaining margin. Returns the level-by-margin matrix of the remaining margins, one
        row per level of `g` in order.$(_rk_prior_inputs_doc(prior_inputs))"""
    callee = _rk_ast_shared_definition!(definitions, taken, "brm_group_effects_completion",
        arguments, body; doc)
    values = Any[group, active, Expr(:., active, QuoteNode(:tau))]
    a > 1 && push!(values, Expr(:., active, QuoteNode(:L)))
    push!(values, eta)
    append!(values, prior_values)
    push!(statements, _rk_ast_component_call(name, callee, values...))
    name
end

# The `levels(s) x K` scales of a stratified block: every stratum's scale of
# margin `j` takes `priors[j]`. One shared law broadcasts over the whole matrix
# `tau`; distinct laws are stated per margin, one `tau_<j>[levels(s)]` each.
function _rk_ast_stratum_scales(priors, index)
    strata = Expr(:call, :levels, :s)
    if all(isequal(first(priors)), priors)
        prior = first(priors)
        return Expr[Expr(:call, :.~, Expr(:ref, :tau, strata, index),
            _rk_ast_dotted(prior.args[1], prior.args[2:end]...))]
    end
    Expr[Expr(:call, :.~, Expr(:ref, Symbol(:tau_, j), strata),
            _rk_ast_dotted(prior.args[1], prior.args[2:end]...))
        for (j, prior) in enumerate(priors)]
end

# The scales of the stratum labelled `stratum` (`s[i]`, `sg[j]`): a row of the
# shared-law matrix, or each margin's own vector. Only a declaration over
# `levels(s)` reads by label; a matrix collected from the per-margin vectors
# (`hcat`) has positional rows `1:S`, which a String label cannot index.
function _rk_ast_stratum_row_scales(priors, stratum=Expr(:ref, :s, :i))
    all(isequal(first(priors)), priors) && return Expr(:ref, :tau, stratum, :(:))
    Expr(:vect, (Expr(:ref, Symbol(:tau_, j), stratum) for j in eachindex(priors))...)
end

# One `@plate for <index> in <range>` statement whose cell is `cell`.
_rk_ast_plate_cell(index, range, cell) = Expr(:macrocall, Symbol("@plate"),
    LineNumberNode(0), Expr(:for, Expr(:(=), index, range), Expr(:block, cell)))

# Stratified group-level effects: one scale vector (and factor) per stratum.
# `priors` holds one positive prior per margin, shared by every stratum.
# Every level of `g` lies in one stratum (`_brm_group_strata` refuses a level
# that straddles two), so each level's effects have one law.
#
# With a law registry (`laws`, law era 9), the block is stated as its law: the
# level-by-margin matrix `c[levels(g), 1:K]`, each level's row drawn with its
# stratum's scales (and factor), `sg = s[something.(indexin(levels(g), g))]`
# the stratum of each level, in the order of the `levels(g)` axis. The fixed
# source scope imports the `levels` RKPPL reads that axis with
# (`_RK_SOURCE_IMPORTS`). `something.` makes the positions integers (every
# level occurs in `g`): RKPPL names a data-only index of a stratum the graph
# computes (`side = f(h)`) as an index column of its own and gathers only by
# an integer one. A one-margin block reads
# `c[levels(g), 1:1] .~ Normal.(0, tau[sg, 1])`, a correlated one
# `c[j, 1:K] ~ MvNormalCholesky(zeros(K), tau[sg[j], :] .* L[sg[j]])` in a
# plate over `levels(g)`. Each observation reads its level's row, `b[i, :] =
# c[g[i], :]`. The standard overlay draws the standardized `z[levels(g), 1:K]`,
# defines `c` from them and writes each observation's row as the non-centred
# body computes it, with the same operations in the same order: the
# coordinates, the density and the native gradient are the non-centred body's
# exactly (computing `b` from `c` would round some gradients differently).
function _rk_ast_stratified_group_component!(definitions, statements, taken, name,
        group, stratum, K, eta, priors; laws=nothing)
    base = "brm_stratified_group_effects"
    law = _rk_states_law(laws, base)
    priors, prior_inputs, prior_values = _rk_ast_component_prior_inputs(priors,
        (:g, :s, :eta, :tau, :L, :k, :z, :b, :i, (law ? (:c, :sg, :j) : ())...,
            (Symbol(:tau_, j) for j in 1:K)...))
    index = Expr(:call, :(:), 1, K)
    strata, groups = Expr(:call, :levels, :s), Expr(:call, :levels, :g)
    body = Expr(:block, _rk_ast_stratum_scales(priors, index)...)
    K > 1 && push!(body.args, _rk_ast_plate_cell(:k, strata,
        Expr(:call, :~, Expr(:ref, :L, :k), Expr(:call, :LKJCholesky, K, :eta))))
    standardized = Expr(:call, :.~, Expr(:ref, :z, groups, index), _rk_ast_dotted(:Normal, 0, 1))
    # The non-centred value of a row read at stratum `at` and level `level`
    # (an index expression or a plate's loop variable):
    # `tau[at, :] .* z[level, :]`, or `(tau[at, :] .* L[at]) * z[level, :]`.
    fresh(x) = x isa Expr ? copy(x) : x
    function noncentred(at, level)
        raw = Expr(:ref, :z, fresh(level), :(:))
        scale = _rk_ast_stratum_row_scales(priors, fresh(at))
        K == 1 ? Expr(:call, :.*, scale, raw) :
            Expr(:call, :*, Expr(:call, :.*, scale, Expr(:ref, :L, fresh(at))), raw)
    end
    rows(value) = _rk_ast_plate_cell(:i, Expr(:call, :eachindex, :g),
        Expr(:(=), Expr(:ref, :b, :i, index), value))
    observation_rows = rows(noncentred(Expr(:ref, :s, :i), Expr(:ref, :g, :i)))
    if law
        push!(body.args, Expr(:(=), :sg,
            Expr(:ref, :s, Expr(:., :something,
                Expr(:tuple, Expr(:call, :indexin, copy(groups), :g))))))
        level_stratum = Expr(:ref, :sg, :j)
        if K == 1
            push!(body.args, Expr(:call, :.~, Expr(:ref, :c, groups, index),
                _rk_ast_dotted(:Normal, 0, Expr(:ref, :tau, :sg, 1))))
            levels_value = Expr(:(=), :c, Expr(:call, :.*, Expr(:ref, :tau, :sg, 1), :z))
        else
            push!(body.args, _rk_ast_plate_cell(:j, groups, Expr(:call, :~,
                Expr(:ref, :c, :j, index), Expr(:call, :MvNormalCholesky,
                    Expr(:call, :zeros, K), Expr(:call, :.*,
                        _rk_ast_stratum_row_scales(priors, copy(level_stratum)),
                        Expr(:ref, :L, copy(level_stratum)))))))
            levels_value = _rk_ast_plate_cell(:j, groups,
                Expr(:(=), Expr(:ref, :c, :j, index), noncentred(level_stratum, :j)))
        end
        push!(body.args, rows(Expr(:ref, :c, Expr(:ref, :g, :i), :(:))))
        overlay = Any[standardized, levels_value, observation_rows]
    else
        push!(body.args, standardized, observation_rows)
    end
    push!(body.args, Expr(:return, :b))
    correlation = K > 1 ? (:eta,) : ()
    factor = K > 1 ? ", a Cholesky factor `L[k] ~ LKJCholesky($K, eta)` per stratum" : ""
    doc = law ? @_rk_definition_doc("""
        Group-level effects of grouping `g` whose scales$(K > 1 ? " and correlation" : "") differ by stratum `s`.

        Draws one scale per stratum and margin$factor, and the level-by-margin matrix
        `c[levels(g), 1:$K]`: $(K > 1 ? "each row `c[j, :] ~ MvNormal(0, Diagonal(tau[sg[j], :]) * L[sg[j]] * L[sg[j]]' * Diagonal(tau[sg[j], :]))`" :
            "each entry `c[j, 1] ~ Normal(0, tau[sg[j], 1])`"), where `sg[j]` is the stratum of
        level `j`. Returns one row per observation `i`, its level's row `c[g[i], :]`. RKBRMI
        samples it non-centred, from standardized effects `z[levels(g), 1:$K] ~ Normal(0, 1)`, a
        reparametrization it merges in after the model is written.$(_rk_prior_inputs_doc(prior_inputs))""") :
        @_rk_definition_doc """
        Group-level effects of grouping `g` whose scales$(K > 1 ? " and correlation" : "") differ by stratum `s`.

        Draws one scale per stratum and margin$(K > 1 ? ", a Cholesky factor `L[k] ~ LKJCholesky($K, eta)` per stratum" : "")
        and standardized effects `z[levels(g), 1:$K] ~ Normal(0, 1)`. Returns one row per
        observation `i`, its level's effects scaled by its stratum's scales$(K > 1 ? " and factor" : "").$(_rk_prior_inputs_doc(prior_inputs))"""
    callee = _rk_ast_shared_definition!(definitions, taken,
        base, (:g, :s, correlation..., prior_inputs...), body; doc)
    law && _rk_record_law!(laws, callee, overlay)
    push!(statements, _rk_ast_component_call(name, callee, group, stratum,
        (K > 1 ? (eta,) : ())..., prior_values...))
    name
end

# An HSGP effect allocates its length scale(s), marginal scale and basis
# weights and returns the spectral-weighted basis product. `inputs` pairs its
# data arguments with their main-block values: the axes of a
# squared-exponential term, or a periodic term's prepared basis and
# frequencies. The validity floor is passed in where a prior reads it.
# `truncated=true` bounds each length scale below by its floor with
# `restricted`: the prior's density on that support, not renormalized, as
# SBBRMI's `real<lower=floor>` declaration (brm-use hsgp-priors.md). An
# explicit prior naming `length_scale_floor` arrives with the floor inside its
# own law and `truncated=false`, so a `truncated(...)` there keeps its normalizer.
#
# With a law registry (`laws`, law era 3) the effect states its weights as their
# law, `beta[extent] .~ Normal.(0, spectral_scale)`, and `value` is the
# pre-scaled value graph reading `beta` (`_rk_ast_hsgp_spectral!`). Its overlay
# is the non-centred body's draw: `beta_raw[extent] .~ Normal.(0, 1)` and
# `beta = beta_raw .* spectral_scale`.
function _rk_ast_hsgp_component!(definitions, statements, taken, name, inputs,
        floors, rho_priors, sigma_prior, value, extent; scales, truncated=true,
        base="brm_hsgp_effect", laws=nothing)
    formals = first.(inputs)
    priors, prior_inputs, prior_values = _rk_ast_component_prior_inputs(
        [rho_priors; sigma_prior],
        (formals..., :rho_floor, :rho_iso, :rho, :sigma, :beta_raw, :spectral_scale,
            (laws === nothing ? () : (:beta,))...,
            (Symbol(:rho_, j) for j in eachindex(rho_priors))...))
    rho_priors, sigma_prior = priors[1:end-1], last(priors)
    body = Expr(:block)
    floor_argument = truncated ? (:rho_floor,) : ()
    if length(rho_priors) == 1
        prior = only(rho_priors)
        truncated && (prior = Expr(:call, :restricted, prior, :rho_floor, Inf))
        push!(body.args, _rk_ast_hyper_statement(:rho_iso, prior))
    else
        rhos = Symbol[]
        for (j, prior) in enumerate(rho_priors)
            rho = Symbol(:rho_, j)
            push!(rhos, rho)
            truncated && (prior = Expr(:call, :restricted, prior,
                Expr(:ref, :rho_floor, j), Inf))
            push!(body.args, _rk_ast_hyper_statement(rho, prior))
        end
        push!(body.args, Expr(:(=), :rho, Expr(:vect, rhos...)))
    end
    push!(body.args, _rk_ast_hyper_statement(:sigma, sigma_prior))
    standardized = Expr(:call, :.~, Expr(:ref, :beta_raw, extent), _rk_ast_dotted(:Normal, 0, 1))
    # The weights' spectral scales, a value of the component that learned SVI
    # centering reads (src/nlme_svi_centering.jl).
    if laws === nothing
        push!(body.args, standardized, Expr(:(=), :spectral_scale, scales))
    else
        push!(body.args, Expr(:(=), :spectral_scale, scales), Expr(:call, :.~,
            Expr(:ref, :beta, extent), _rk_ast_dotted(:Normal, 0, :spectral_scale)))
    end
    push!(body.args, Expr(:return, value))
    periodic = occursin("periodic", base)
    lengths = length(rho_priors) == 1 ? "the length scale `rho_iso`" :
        "one length scale per axis, `rho = [$(join(("rho_$j" for j in eachindex(rho_priors)), ", "))]`"
    floor = !truncated ? "" : length(rho_priors) == 1 ?
        ", bounded below by the floor `rho_floor` the basis resolves (its prior's density on that support, not renormalized)" :
        ", each bounded below by its axis's floor in `rho_floor` the basis resolves (each prior's density on that support, not renormalized)"
    doc = laws !== nothing ? @_rk_definition_doc("""
        A $(periodic ? "periodic " : "")Hilbert-space Gaussian-process (HSGP) effect.

        Draws $lengths$floor, the marginal scale `sigma` and the basis coefficients
        `beta ~ Normal(0, spectral_scale)`: each basis function's coefficient has the square
        root of the covariance's spectral density at its frequency as its scale. The effect
        at the rows is the basis times the coefficients. RKBRMI samples the coefficients
        non-centred, `beta = beta_raw .* spectral_scale` from `beta_raw ~ Normal(0, 1)`, a
        reparametrization it merges in after the model is written.$(_rk_prior_inputs_doc(prior_inputs))""") :
        @_rk_definition_doc """
        A $(periodic ? "periodic " : "")Hilbert-space Gaussian-process (HSGP) effect.

        Draws $lengths$floor, the marginal scale `sigma` and standardized basis
        coefficients `beta_raw ~ Normal(0, 1)`. Each basis function is weighted by the
        square root of the covariance's spectral density (`spectral_scale`), and the
        effect at the rows is the basis times the weighted coefficients.$(_rk_prior_inputs_doc(prior_inputs))"""
    callee = _rk_ast_shared_definition!(definitions, taken, base,
        (formals..., floor_argument..., prior_inputs...), body; doc)
    laws === nothing || _rk_record_law!(laws, callee, Any[standardized,
        Expr(:(=), :beta, Expr(:call, :.*, :beta_raw, :spectral_scale))])
    push!(statements, _rk_ast_component_call(name, callee, last.(inputs)...,
        (truncated ? (floors,) : ())..., prior_values...))
    name
end
