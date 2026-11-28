# Fitted states of the older smooth-term spelling, the one BRM wrote until an
# `hsgp` term became a fitted basis and a draw (CHANGELOG, "is restructured").
#
# That spelling named a smooth term for its axes (`hsgp_east_north_2`), wrote an
# `hsgp` term as five main-block statements and held its fit as three values:
# `<id>_modes`, `<id>_settings` and the vector `<id>_fit`
# (`_rk_hsgp_fit_index`). The current program (src/rk_smooth_program.jl) names a
# one-term predictor's draw for the predictor and holds one tuple, `<id>_basis`.
# Both compute the same numbers from the same draws in the same order, so a
# state of the older program replays on the current one once its fitted values
# are regrouped and its names follow. The older program is recognised by
# emitting it again (`_rk_with_legacy_smooth`) and comparing it whole with the
# state's.

# Whether a stored program is of the older spelling with an `hsgp`
# term: only that spelling defines a `brm_hsgp_spectral_graph`.
_rk_older_smooth_program(program) = any(statement ->
    startswith(statement, "definition: ") && occursin("brm_hsgp_spectral_graph", statement),
    program)

# Whether a plan holds a term the two spellings write differently.
_rk_has_smooth_terms(plan) = any(term -> term.kind in (:hsgp, :spline),
    (term for predictor in _rk_replay_predictors(plan) for term in predictor.terms))

# `name`'s place among `older`'s main-block definitions `name = f(…)`, by what
# it reads.
function _rk_older_definition(older, test)
    for statement in older.main.args
        statement = _brm_undoc(statement)
        Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || continue
        test(statement.args[2]) && return statement.args[1]
    end
    nothing
end

# The current fitted basis of `term` from the three values the older program
# (`older`, the term as `old`) held for it, in the layout
# `_rk_ast_hsgp_basis_fit!` returns.
function _rk_converted_hsgp_basis(values, old, term, older; prefix)
    options = old.options
    reads(name) = rhs -> name !== nothing && name in _rk_source_symbols!(Set{Symbol}(), rhs)
    copies(input) = rhs -> Meta.isexpr(rhs, :call, 2) && rhs.args[1] === :copy &&
        rhs.args[2] === input
    modes_name = _rk_older_definition(older, copies(options.modes))
    settings_name = _rk_older_definition(older, copies(options.settings))
    fit_name = _rk_older_definition(older, rhs -> Meta.isexpr(rhs, :call) &&
        startswith(string(rhs.args[1]), "brm_hsgp_fit_graph") &&
        (reads(modes_name)(rhs) || reads(settings_name)(rhs)))
    held(name) = name === nothing ? nothing : get(values, name, nothing)
    modes, settings, fit = held(modes_name), held(settings_name), held(fit_name)
    missing_value(what) = error("$prefix: the fitted state of the older program does " *
        "not hold $what of `hsgp` term `$(options.id)`, so it cannot be read by this " *
        "BayesianRegressionModels version ($(pkgversion(@__MODULE__))); export the " *
        "state again from the fit with this version (`brm_fitted_state`)")
    modes === nothing && missing_value("the basis counts")
    v = _rk_hsgp_variant(term)
    owned = Symbol[name for name in (modes_name, settings_name, fit_name) if name !== nothing]
    # The length-scale floor of the older program is a value of its own.
    for statement in older.main.args
        statement = _brm_undoc(statement)
        Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || continue
        any(name -> reads(name)(statement.args[2]), owned) && push!(owned, statement.args[1])
    end
    if v.periodic
        settings === nothing && missing_value("the period")
        return (modes, Float64[settings[1]], (v.anchored ? (Float64[settings[2]],) : ())...),
            owned
    end
    D = length(term.columns)
    index = _rk_hsgp_fit_index(options, D)
    if fit !== nothing
        center = Float64[fit[index.center(j)] for j in 1:D]
        width = Float64[fit[index.width(j)] for j in 1:D]
    else
        settings === nothing && missing_value("the domain")
        center = Float64[settings[D + 2j - 1] for j in 1:D]
        width = Float64[settings[D + 2j] for j in 1:D]
    end
    pieces = Any[modes, center, width]
    if v.clamped
        fit === nothing && missing_value("the training range")
        push!(pieces, Float64[fit[index.lower(j)] for j in 1:D],
            Float64[fit[index.upper(j)] for j in 1:D])
    end
    if v.anchored
        settings === nothing && missing_value("the anchor")
        offset = D + (options.fixed_fits === nothing ? 0 : 2D)
        push!(pieces, Float64[settings[offset + j] for j in 1:D])
    end
    if v.orthogonal !== nothing && v.fitted
        fit === nothing && missing_value("the projection")
        B = prod(modes)
        if !v.by_level && v.orthogonal === :intercept
            push!(pieces, Float64[fit[index.columns + b] for b in 1:B])
        elseif !v.by_level
            push!(pieces, fit[index.axis_mean], fit[index.axis_ss],
                Float64[fit[index.columns + b] for b in 1:B],
                Float64[fit[index.columns + B + b] for b in 1:B])
        else
            # One block per level from `index.projection`: the column means, after
            # the axis mean and sum of squares and followed by the slopes when
            # the basis is orthogonal to the linear term.
            linear = v.orthogonal === :linear
            stride = linear ? 2 + 2B : B
            G, rest = divrem(length(fit) - index.projection, stride)
            rest == 0 || missing_value("a whole projection per level")
            block(g) = fit[index.projection + (g - 1) * stride .+ (1:stride)]
            if linear
                push!(pieces, Float64[block(g)[1] for g in 1:G],
                    Float64[block(g)[2 + b] for b in 1:B, g in 1:G],
                    Float64[block(g)[2 + B + b] for b in 1:B, g in 1:G])
            else
                push!(pieces, Float64[block(g)[b] for b in 1:B, g in 1:G])
            end
        end
    end
    Tuple(pieces), owned
end

# A coordinate of a renamed term keeps its place under the term's current name:
# `hsgp_east_north_2.rho_iso` is `season_cos.rho_iso`.
function _rk_smooth_coordinate(name::Symbol, ids)
    text = string(name)
    cut = findfirst('.', text)
    cut === nothing && return name
    id = get(ids, Symbol(SubString(text, 1, prevind(text, cut))), nothing)
    id === nothing ? name : Symbol(id, SubString(text, cut))
end

# The names a term's options hold in the older and the current plan, paired.
_rk_option_names!(names, old::Symbol, new::Symbol) = (old === new || (names[old] = new); names)
function _rk_option_names!(names, old::Union{Tuple,AbstractVector}, new::Union{Tuple,AbstractVector})
    length(old) == length(new) && foreach((a, b) -> _rk_option_names!(names, a, b), old, new)
    names
end
function _rk_option_names!(names, old::NamedTuple, new::NamedTuple)
    foreach(key -> _rk_option_names!(names, old[key], new[key]), intersect(keys(old), keys(new)))
    names
end
_rk_option_names!(names, _old, _new) = names

# The main-block definitions `name = f(…)` of `program` with `f` among
# `callees`, in order.
function _rk_definitions_calling(program, callees)
    names = Symbol[]
    for statement in program.main.args
        statement = _brm_undoc(statement)
        Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol &&
            Meta.isexpr(statement.args[2], :call) && statement.args[2].args[1] in callees &&
            push!(names, statement.args[1])
    end
    names
end

# The fitted state `state` of the older program (`older`, planned as
# `older_plan`) as a state of the current one (`emitted`, `plan`, its statements
# `program`).
function _rk_current_smooth_state(state, older_plan, older, plan, emitted, program; prefix)
    values = Dict{Symbol,Any}(pairs(state.fitted.values))
    recorded = Dict{Symbol,Any}(pairs(state.fitted.inputs))
    ids = Dict{Symbol,Symbol}()
    # What a renamed term calls a value or a fit-role input of its own.
    value_names = Dict{Symbol,Symbol}()
    input_names = Dict{Symbol,Symbol}()
    copies(input) = rhs -> Meta.isexpr(rhs, :call, 2) && rhs.args[1] === :copy &&
        rhs.args[2] === input
    function same!(names, old, new)
        old === nothing || new === nothing || old === new || (names[old] = new)
        nothing
    end
    converted = Dict{Symbol,Any}()
    for (old_predictor, predictor) in zip(_rk_replay_predictors(older_plan),
            _rk_replay_predictors(plan))
        for (old, term) in zip(old_predictor.terms, predictor.terms)
            term.kind in (:hsgp, :spline) || continue
            old.kind === term.kind || error("$prefix: internal: the older and the " *
                "current plan order their terms differently")
            ids[old.options.id] = term.options.id
            # A name the planner minted for the term (its group index, its row
            # mask, a coordinate field's grid and prior) follows the term's
            # name, as a fitted value and as a fit-role input alike.
            for key in intersect(keys(old.options), keys(term.options))
                _rk_option_names!(value_names, old.options[key], term.options[key])
                _rk_option_names!(input_names, old.options[key], term.options[key])
            end
            if term.kind === :spline
                # A spline is written the same way in both; only its names follow.
                k_old, k = get(old.options, :k_fit, nothing), get(term.options, :k_fit, nothing)
                same!(input_names, k_old, k)
                k === nothing || same!(value_names, _rk_older_definition(older, copies(k_old)),
                    _rk_older_definition(emitted, copies(k)))
                continue
            end
            # A spatial × periodic term is written the same way, under the
            # same names, in both.
            get(term.options, :cov, :exp_quad) === :space_periodic && continue
            basis, owned = _rk_converted_hsgp_basis(values, old, term, older; prefix)
            foreach(name -> delete!(values, name), owned)
            name = _rk_older_definition(emitted, rhs -> Meta.isexpr(rhs, :call) &&
                term.options.modes in rhs.args)
            name === nothing && error("$prefix: internal: `hsgp` term " *
                "`$(term.options.id)` has no fitted basis in the current program")
            converted[name] = basis
            # The basis counts, the fit-role mask and the fit-role level codes
            # keep their records under the term's current names. Each settings
            # input holds one number per axis (a period one in all).
            same!(input_names, old.options.modes, term.options.modes)
            same!(input_names, get(old.options, :fit_mask, nothing),
                get(term.options, :fit_mask, nothing))
            same!(input_names, get(old.options, :fit_group_index, nothing),
                get(term.options, :fit_group_index, nothing))
            delete!(recorded, old.options.settings)
            inputs = term.options.inputs
            for input in (inputs.boundary, inputs.center, inputs.width, inputs.anchor)
                input === nothing ||
                    (recorded[input] = (type=Vector{Float64}, size=(length(term.columns),)))
            end
            inputs.period === nothing ||
                (recorded[inputs.period] = (type=Vector{Float64}, size=(1,)))
        end
    end
    fitters = (:brm_t2_fit, :brm_tps_fit)
    foreach((old, new) -> same!(value_names, old, new),
        _rk_definitions_calling(older, fitters), _rk_definitions_calling(emitted, fitters))
    values = Dict{Symbol,Any}(get(value_names, name, name) => value for (name, value) in values)
    merge!(values, converted)
    recorded = Dict{Symbol,Any}(get(input_names, input, input) => record
        for (input, record) in recorded)
    fit_inputs = Set{Symbol}(keys(_rk_plan_fit_inputs(plan)))
    names, reads = _rk_fitted_value_names(emitted, plan, fit_inputs; prefix)
    different(what, held, wanted) = error("$prefix: the fitted state was exported by a " *
        "BayesianRegressionModels version that wrote smooth terms differently, and its " *
        "$what do not convert to this version's ($(pkgversion(@__MODULE__))): it holds " *
        "$(sort!(collect(setdiff(held, wanted)))) and lacks " *
        "$(sort!(collect(setdiff(wanted, held)))). Export the state again from the fit " *
        "with this version (`brm_fitted_state`).")
    Set(keys(values)) == Set(names) || different("fitted values", keys(values), names)
    issubset(fit_inputs, keys(recorded)) ||
        different("fit-role inputs", keys(recorded), fit_inputs)
    frozen = typeof(state.fitted)(
        NamedTuple{Tuple(names)}(Tuple(values[name] for name in names)),
        NamedTuple(input => recorded[input] for input in sort!(collect(fit_inputs))))
    # A fit the planner keyed by a term's id is held under its current one.
    fits = Dict{Tuple{Symbol,Symbol},Any}((tag, get(ids, name, name)) => fit
        for ((tag, name), fit) in state.fits)
    BRMFittedState(state.format, frozen, sort!(collect(fit_inputs)), reads,
        Dict{Symbol,Symbol}(_rk_plan_fit_inputs(plan)), fits, state.constants,
        state.scalars, state.declaration, program,
        Symbol[_rk_smooth_coordinate(name, ids) for name in state.coordinates],
        state.columns, state.responses, state.held_out)
end
