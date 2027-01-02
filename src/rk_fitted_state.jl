# src/rk_fitted_state.jl — a fitted RK model's frozen preprocessing, without
# its training data.
#
# A replay of a fitted RKBRMI (`reprocess`, `rk_design_binder`) binds the
# training columns as fit-role inputs (`_rk_fit_twin!`), and RKPPL's bind-time
# evaluation recomputes every fitted value from them (user principle 077lr1b:
# preprocessing in-graph, frozen by partial evaluation). The emitted program
# names each value it fits from those inputs (`_rk_ast_fitted_value!`:
# `age_fit_mean = brm_covariate_mean(age_fit)`), so the fitted values can stand
# in for the training columns. `brm_fitted_state` exports them (RKPPL's
# `frozen_values`), together with the fits the planner computes in Julia
# (`_brm_fitted`), the `constant(...)` values and the fit's coordinates, and
# `RKBRMI(brmi, state)` binds a design with them frozen by value (RKPPL's
# `bind_data(...; frozen)`): the fit's own program, with the fit-role inputs
# absent.

"""
    BRMFittedState

The frozen preprocessing of a fitted `RKBRMI`:
what [`brm_fitted_state`](@ref) returns. It holds

- `fitted`: the values the emitted program computes from its fit-role inputs
  (`center`/`zscale`/`standardize` means and SDs, group level sets, HSGP
  intervals, …), by the name the program reads them under, as RKPPL's
  `frozen_values` record (`fitted.values`). The record also holds the element
  type and size of each fit-role input, never its values. When reading a
  grouped HSGP that embedded its labels, the newly introduced grouping input
  is absent and its size is the number of saved labels;
- `fitted_reads` and `fit_twins`: the fit-role inputs each fitted value is
  fitted from, and the data column each fit-role input copies, so a replay that
  resamples a grouping refits that grouping's values from its own data;
- `fits`: the fits the planner computes in Julia (factor and `mo` level sets,
  spline fits), and which assignments produced data columns with what element
  types, keyed by what they fit;
- `constants`: the `name = constant(expr)` values;
- `scalars` holds numeric scalar data inputs other than responses, including
  prior arguments and inputs of `constant(...)`, and raw data arrays read only
  by a prior in the main program. Omitted fields take their fitted values. A
  supplied prior argument must equal its fitted value, whether literal or read
  by name in the program.
- `declaration`: the authored model as text, with the names BRM generated,
  which a replay's model must repeat. `show(brm_source(rk))` prints it for a
  reader. A 0.2 declaration can gain the explicit Julia spellings
  (broadcast dots, `Ref(...)`, positional per-entry bounds, `vcat.(...)`,
  left-nested `+`/`*` chains, postfix `'`, and resugared cell bijections),
  including in declarations with inline component calls, when the entire
  emitted program still matches;
- `program` holds the emitted program and the inputs it checks on replay.
  Each component call records arrays read only by its prior and scalar
  record fields the prior reads. A replay may reorder records by key.
  It must keep these inputs unchanged for each record. If an earlier
  export omitted such an input for a retained call, export the state
  again from the original fit, or refit if it is unavailable. Older
  spellings of macro locations, ragged joins, undotted cell addition and
  subtraction, n-ary dotted sums and products, and grouped HSGP levels are
  recognized when the program matches;
- `coordinates`: the names of the fit's unconstrained coordinates;
- `columns`: the element type of each data column of the fit (a scalar's type);
- `responses`: response names in the model. A response omitted at fit time
  stays unobserved on replay, even when the design supplies its values.
  Its element type is stored under `(:omitted_response, name)` in `fits`;
- the rows in which an `mi(x)` covariate was missing are stored under
  `(:missing_rows, x)` in `fits`, since the fit's draws hold one value for each;
- the exporting `BayesianRegressionModels` version (`VersionNumber`) is stored
  under `(:brm_version, :export)` in `fits` (absent in states exported before
  version recording);
- `held_out`: legacy response marks, retained to read format-2 states. New fits store `()`.

Level sets include the group labels of the fitted subjects; means, SDs, level
sets and basis fits summarize the training data. A prior that reads an entire
array retains the array itself. The state round-trips through `Serialization`.
"""
struct BRMFittedState
    format::Int
    fitted::Any
    fit_inputs::Vector{Symbol}
    fitted_reads::Dict{Symbol,Vector{Symbol}}
    fit_twins::Dict{Symbol,Symbol}
    fits::Dict{Tuple{Symbol,Symbol},Any}
    constants::Dict{Symbol,Any}
    scalars::Dict{Symbol,Any}
    declaration::String
    program::Vector{String}
    coordinates::Vector{Symbol}
    columns::Dict{Symbol,Any}
    responses::Vector{Symbol}
    held_out::Tuple{Vararg{Symbol}}
end

const _BRM_FITTED_STATE_FORMAT = 2
const _BRM_FITTED_STATE_VERSION_KEY = (:brm_version, :export)

# The generated parameters a backend of `rk_generated_replay` holds as
# coordinates (`RKBRMI`'s `keep`). Its state's coordinates include them.
const _BRM_FITTED_STATE_KEPT_KEY = (:kept, :sites)
_rk_kept_sites(state::BRMFittedState) =
    Tuple(get(state.fits, _BRM_FITTED_STATE_KEPT_KEY, Symbol[]))

function _rk_fitted_state_version(state::BRMFittedState)
    v = get(state.fits, _BRM_FITTED_STATE_VERSION_KEY, nothing)
    v isa VersionNumber ? v : nothing
end

"""
    brm_fitted_state(rk::RKBRMI) -> BRMFittedState

Export the frozen preprocessing of the fitted model `rk` as a
[`BRMFittedState`](@ref) that holds the fitted values. A model is exported
only when every value its program fits from the training data is a fitted
value the state holds. Otherwise the error names the statement that still
reads a training column, and that model is replayed with
[`reprocess`](@ref) on the training fit instead.
"""
Base.@nospecializeinfer function brm_fitted_state(@nospecialize(rk::RKBRMI))
    names, reads = _rk_fitted_value_names(rk; prefix="brm_fitted_state")
    emitted = _rk_retained_program(rk)
    fit_inputs = Set{Symbol}(keys(_rk_plan_fit_inputs(rk.plan)))
    # A replay can share the fit's executable graph even when its redrawn
    # groups have a different size. Export the coordinates of this binding.
    coordinates = rk.model_plan === rk.plan ? _rk_layout_coordinate_names(rk) :
        _rk_bound_coordinate_names(rk)
    fits = merge!(_rk_recorded_fits(rk), _rk_recorded_missing_rows(rk))
    version = pkgversion(@__MODULE__)
    version === nothing || (fits[_BRM_FITTED_STATE_VERSION_KEY] = version)
    isempty(rk.keep) || (fits[_BRM_FITTED_STATE_KEPT_KEY] = collect(Symbol, rk.keep))
    BRMFittedState(_BRM_FITTED_STATE_FORMAT, _rk_frozen_values(rk, names),
        sort!(collect(fit_inputs)), reads,
        Dict{Symbol,Symbol}(_rk_plan_fit_inputs(rk.plan)),
        fits,
        _rk_fitted_constants(rk), _rk_fitted_scalars(rk),
        _brm_declaration_text(brm_source(rk)),
        _rk_replay_statements(emitted, rk.plan), coordinates,
        _rk_fitted_column_types(rk),
        sort!(collect(_rk_observed_names(rk.plan))),
        rk.fitted === nothing ? () : rk.fitted.state.held_out)
end

Base.@nospecializeinfer function _rk_fitted_scalars(@nospecialize(rk::RKBRMI))
    scalars = rk.fitted === nothing ? _rk_replay_scalars(rk) : deepcopy(rk.fitted.state.scalars)
    for name in _rk_data_response_names(rk.plan)
        delete!(scalars, name)
    end
    scalars
end

# The export below compiles once for every model too: a state exported in the
# process that opens it must not have compiled the open's per-model methods.
Base.@nospecializeinfer function _rk_fitted_column_types(@nospecialize(rk::RKBRMI))
    columns = rk.fitted === nothing ? Dict{Symbol,Any}() : copy(rk.fitted.state.columns)
    for (name, value) in _rk_training_columns(parent(rk))
        columns[name] = value isa AbstractArray ? eltype(value) : typeof(value)
    end
    for value in values(rk.plan.columns)
        _rk_omitted_column(value) && delete!(columns, value.name)
    end
    columns
end

# Select graph summaries without rerunning the planner's fit collection.
# A data-free backend already binds those summaries from its fitted record.
# `spelled` gives the spelling of the program whose fitted values are meant: what
# an identity or a carry of an earlier BRM holds is read in the spelling it was
# written in (`_rk_constant_literals`).
Base.@nospecializeinfer function _rk_fitted_value_names(@nospecialize(rk::RKBRMI); prefix,
        spelled=identity)
    _rk_design_checked(rk.plan) || error(
        "$prefix: a $(nameof(typeof(rk.plan))) program has no fitted-state export")
    for predictor in _rk_regression(rk.plan).predictors, term in predictor.terms
        reason = _rk_fitted_state_boundary(term)
        reason === nothing || error("$prefix: $reason; replay this model with " *
            "`reprocess(rk, new_data)` on the training fit")
    end
    emitted = spelled(_rk_retained_program(rk))
    fit_inputs = Set{Symbol}(keys(_rk_plan_fit_inputs(rk.plan)))
    _rk_fitted_value_names(emitted, rk.plan, fit_inputs; prefix)
end

# A term whose fit no summary of the training data stands in for: a thin-plate
# basis keeps every distinct training value of its axis as a knot (`_brm_fit_spline`).
_rk_fitted_state_boundary(term) = term.kind === :spline && term.options.kind === :tps ?
    "`s($(only(term.columns)))` builds its thin-plate basis from every distinct " *
    "training value of `$(only(term.columns))` (its knots), so a fitted state would hold " *
    "that training column's values" :
    term.kind === :car ?
    "`car($(term.options.source))` reads its fitted adjacency graph as data columns, " *
    "which a fitted state does not export yet" : nothing

# The fitted values of an emitted program: its data-only definitions that read
# fit-role inputs (or other such definitions) and no other data, which a
# statement of another kind reads. Every other statement must read none of
# them, so the fitted values are all a replay needs from the training data.
# Returns their names, and for each the fit-role inputs it is fitted from.
function _rk_fitted_value_names(emitted, plan, fit_inputs::Set{Symbol}; prefix)
    fitted = _rk_fitted_definitions(emitted, plan, fit_inputs)
    terminal = Symbol[]
    for (statement, reads) in _rk_statement_reads(emitted, plan)
        _rk_fitted_definition(statement, fitted) === nothing || continue
        direct = intersect(reads, fit_inputs)
        isempty(direct) || error(
            "$prefix: `$(sprint(Base.show_unquoted, statement))` reads the " *
            "training data (`$(join(sort!(collect(direct)), "`, `"))`) beside " *
            "other values, so its fitted value cannot be exported yet; replay " *
            "this model with `reprocess(rk, new_data)` on the training fit")
        for name in reads
            haskey(fitted, name) && !(name in terminal) && push!(terminal, name)
        end
    end
    sort!(terminal), Dict{Symbol,Vector{Symbol}}(name => sort!(collect(fitted[name]))
        for name in terminal)
end

# Each statement with the data it reads. A matrix supplied as a fit-role
# input is bound by name outside the vector columns.
function _rk_statement_reads(emitted, plan)
    data = Set{Symbol}(keys(plan.columns))
    for (name, value) in _rk_input_bindings(plan)
        value isa AbstractArray && push!(data, name)
    end
    for statement in emitted.main.args
        _rk_source_assignments!(data, statement)
        _rk_source_outputs!(data, statement)
    end
    map(filter(statement -> statement isa Expr, emitted.main.args)) do statement
        bare = _brm_undoc(statement)
        rhs = Meta.isexpr(bare, :(=), 2) ? bare.args[2] : bare
        (statement, intersect(_rk_source_symbols!(Set{Symbol}(), rhs), data))
    end
end

# The definitions an emitted program fits from `inputs` alone: each `name = …`
# that reads data, all of it `inputs` or such definitions before it. Maps each
# to the inputs it is fitted from.
function _rk_fitted_definitions(emitted, plan, inputs::Set{Symbol})
    fitted = Dict{Symbol,Set{Symbol}}()
    for (statement, reads) in _rk_statement_reads(emitted, plan)
        statement = _brm_undoc(statement)
        Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol &&
            !isempty(reads) && all(name -> name in inputs || haskey(fitted, name), reads) ||
            continue
        fitted[statement.args[1]] = union(intersect(reads, inputs),
            (fitted[name] for name in reads if haskey(fitted, name))...)
    end
    fitted
end
function _rk_fitted_definition(statement, fitted)
    statement = _brm_undoc(statement)
    Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol &&
        haskey(fitted, statement.args[1]) ? statement.args[1] : nothing
end

# The fits the planner computes in Julia, recorded while it plans the fit's own
# data as a frozen replay of itself (`_brm_fitted`).
Base.@nospecializeinfer function _rk_recorded_fits(@nospecialize(rk::RKBRMI))
    record = Dict{Tuple{Symbol,Symbol},Any}()
    # A response absent at fit time stays unobserved, even when the design
    # supplies values for it. Keep the element type used to declare it.
    for value in values(rk.plan.columns)
        _rk_omitted_column(value) && (record[(:omitted_response, value.name)] = eltype(value))
    end
    # A replay can retain a template with different rows. Only its redrawn
    # groups have acquired new levels. Record those from the current rows,
    # keeping predictor fits and priors from training or the saved state.
    rows = rk.replay_rows
    redrawn = rows !== nothing && !isempty(rows.frozen.resample)
    if rk.fitted !== nothing
        template = brm_source(rk)
        data = _rk_brmi_data(redrawn ? rows.brmi : template, rk.fitted.state)
        _rk_fitted_replay_plan(template, data, rk.fitted.state;
            resample_groups=rk.fitted.resample,
            record, prefix="brm_fitted_state", inactive=_rk_regression(rk.plan).inactive)
        return record
    end
    frozen = redrawn ? rows.frozen : _BRMFrozenReplay(_rk_frozen_training(parent(rk)), Set{Symbol}())
    model = redrawn ? rows.brmi : parent(rk)
    constants = redrawn ? rows.constants : _rk_fitted_constants(rk)
    _brm_with_frozen_replay(_RKFrozenPlanning(model, constants, nothing,
        _rk_regression(rk.plan).inactive),
        _BRMFrozenReplay(frozen.training, frozen.resample, nothing, record))
    record
end

# The rows whose missing entries `rk` samples, which its draws hold by position.
# They describe the rows of one binding and are no preprocessing, so what compares
# or fingerprints preprocessing (`_rk_recorded_fits`) leaves them out. A replay of
# a state that lacks them could not be checked, and does not claim them either.
Base.@nospecializeinfer function _rk_recorded_missing_rows(@nospecialize(rk::RKBRMI))
    record = Dict{Tuple{Symbol,Symbol},Any}()
    for (source, rows) in _rk_completion_rows(rk.plan)
        key = (:missing_rows, source)
        rk.fitted === nothing || !isempty(rk.fitted.resample) ||
            haskey(rk.fitted.state.fits, key) || continue
        record[key] = rows
    end
    record
end

Base.@nospecializeinfer function _rk_fitted_constants(@nospecialize(rk::RKBRMI))
    # A data-free replay's declaration holds its new rows. Its constants were
    # bound from the saved state, so evaluating that declaration would refit.
    rk.fitted === nothing || return deepcopy(rk.fitted.state.constants)
    Dict{Symbol,Any}(c.name => c.value
        for c in last(_brm_resolve_constants(parent(rk); prefix="brm_fitted_state")))
end

# A 0.2 export could spell entrywise statements without explicit Julia syntax
# (`y ~ Normal(mu, s)`, `a + b + c`, `censored(D; lower=lo)`, `Categorical(p)`,
# `MixtureModel(ExprColumn[...], [1 - w, w])`, `adjoint(v)`, and unsugared
# `_brm_bijection` cell keywords), even though its executable program computes
# the same model as the explicit 0.3 declaration. Compare the parsed ASTs
# directionally so only those explicit 0.3 spellings may differ; arbitrary
# helper broadcasts, numeric/name/keyword changes, and reversed dot removal are
# refused. The complete program comparison still follows.
const _RK_EXPLICIT_DOT_BINOPS = Dict{Symbol,Symbol}(
    (v => nameof(k) for (k, v) in _RK_DERIVED_BINOPS)...,
    (v => nameof(k) for (k, v) in _RK_DERIVED_CMP)...,
    :.÷ => :÷, :.\ => :\, :.& => :&, :.| => :|,
)
const _RK_EXPLICIT_DOT_UNARY = Dict{Symbol,Symbol}(:.! => :!, :.- => :-, :.+ => :+)
const _RK_EXPLICIT_BOUND_WRAPPERS = (:censored, :truncated, :restricted)
const _RK_EXPLICIT_UPPER_WRAPPERS = (:interval_censored, :coarsened)
const _RK_EXPLICIT_LAW_WRAPPERS = (:censored, :truncated, :restricted, :interval_censored,
    :coarsened, :weighted, :primary_censored, :double_interval_censored)
const _RK_EXPLICIT_CELL_BUILTINS = Set{Symbol}((
    :normal, :student_t, :lognormal, :bernoulli, :bernoulli_logit, :poisson, :binomial,
    :gamma, :beta, :exponential, :cauchy, :laplace, :logistic, :uniform,
    :inv_logit, :logit, :Phi, :Phi_approx, :fdim,
    :censored, :truncated, :restricted, :interval_censored, :coarsened, :weighted,
    :primary_censored, :double_interval_censored,
    :family_by, :LocationScale, :MixtureModel, :Ordinal, :OrderedLogistic, :Categorical,
))
const _RK_EXPLICIT_COLUMN_TYPES = Set{Symbol}((
    :AbstractColumn, :ExprColumn, :NamedColumn, :DataColumn, :Any,
))

function _rk_explicit_declaration(current::AbstractString, stored::AbstractString)
    sentinel = "__brm_generated_callable__"
    while occursin(sentinel, current) || occursin(sentinel, stored)
        sentinel *= "_"
    end
    cur = _rk_parse_declaration(current, sentinel)
    sto = _rk_parse_declaration(stored, sentinel)
    (cur === nothing || sto === nothing) && return false
    _rk_explicit_expr(cur, sto)
end

# `_brm_stable_declaration` replaces generated callable names with `#generated`,
# which Julia would otherwise read as a line comment. Replace occurrences
# outside string literals and `#= ... =#` block comments with `sentinel`.
function _rk_declaration_parse_text(text::AbstractString, sentinel::String)
    occursin("#generated", text) || return String(text)
    io = IOBuffer()
    i = firstindex(text)
    last_i = lastindex(text)
    in_string = false
    block_comment = 0
    while i <= last_i
        c = text[i]
        if in_string
            write(io, c)
            if c == '\\' && i < last_i
                i = nextind(text, i)
                write(io, text[i])
            elseif c == '"'
                in_string = false
            end
            i = nextind(text, i)
            continue
        end
        if block_comment > 0
            if startswith(SubString(text, i), "#=")
                block_comment += 1
                write(io, "#=")
                i = nextind(text, i, 2)
            elseif startswith(SubString(text, i), "=#")
                block_comment -= 1
                write(io, "=#")
                i = nextind(text, i, 2)
            else
                write(io, c)
                i = nextind(text, i)
            end
            continue
        end
        if c == '"'
            in_string = true
            write(io, c)
            i = nextind(text, i)
        elseif startswith(SubString(text, i), "#=")
            block_comment = 1
            write(io, "#=")
            i = nextind(text, i, 2)
        elseif startswith(SubString(text, i), "#generated")
            after = nextind(text, i, 10)
            if after > last_i || !(isletter(text[after]) || isdigit(text[after]) || text[after] == '_')
                write(io, sentinel)
                i = after
            else
                write(io, c)
                i = nextind(text, i)
            end
        else
            write(io, c)
            i = nextind(text, i)
        end
    end
    String(take!(io))
end

_rk_is_ident_start(c::Char) =
    isletter(c) || c == '_' || (!isascii(c) && Base.isidentifier(string(c)))
_rk_is_ident_cont(c::Char) =
    isletter(c) || isdigit(c) || c == '_' || c == '!' ||
    (!isascii(c) && Base.isidentifier(string('a', c)))

function _rk_in_index_bracket(stack::Vector{Tuple{Symbol,Int,Bool}})
    for idx in length(stack):-1:1
        kind = stack[idx][1]
        kind === :index_bracket && return true
        kind in (:paren, :brace) || return false
    end
    false
end

function _rk_skip_delimited(text::AbstractString, i::Int, last_i::Int, delim::AbstractString)
    n = ncodeunits(delim)
    i = nextind(text, i, n)
    triple = n == 3
    q = delim[1]
    while i <= last_i
        c = text[i]
        if c == '\\' && i < last_i
            i = nextind(text, i, 2)
        elseif triple && startswith(SubString(text, i), delim)
            j = nextind(text, i, 3)
            extra = 0
            while extra < 2 && j <= last_i && text[j] == q
                i = nextind(text, i)
                j = nextind(text, j)
                extra += 1
            end
            return j
        elseif !triple && c == q
            return nextind(text, i)
        else
            i = nextind(text, i)
        end
    end
    0
end

# `_brm_print_source` renders an inline `BRMComponent` call inside `@plate` as
# `lhs ~ function name(...) ... end(args...)` without parentheses around
# `function ... end`, which Julia's parser rejects at `end(...)`. Wrap every
# such unparenthesized `function ... end(...)` (or `end.(...)`) expression in
# parentheses so `Meta.parseall` parses it without altering stored declaration
# strings or digests.
function _rk_parenthesize_inline_functions(text::AbstractString)
    (occursin("function", text) && (occursin("end(", text) || occursin("end.(", text))) ||
        return String(text)
    last_i = lastindex(text)
    i = firstindex(text)
    stack = Tuple{Symbol,Int,Bool}[]
    spans = Tuple{Int,Int}[]
    prev_kind = :start
    prev_word = ""
    adjacent = false
    while i <= last_i
        c = text[i]
        if isspace(c)
            if c == '\n'
                prev_word = ""
                if !isempty(stack) && stack[end][1] in (:array_bracket, :index_bracket) &&
                        !stack[end][3]
                    prev_kind = :start
                end
            end
            adjacent = false
            i = nextind(text, i)
            continue
        end
        sub = SubString(text, i)
        if startswith(sub, "#=")
            depth = 1
            i = nextind(text, i, 2)
            while i <= last_i && depth > 0
                s2 = SubString(text, i)
                if startswith(s2, "#=")
                    depth += 1
                    i = nextind(text, i, 2)
                elseif startswith(s2, "=#")
                    depth -= 1
                    i = nextind(text, i, 2)
                else
                    i = nextind(text, i)
                end
            end
            depth == 0 || return String(text)
            adjacent = false
            continue
        elseif c == '#'
            while i <= last_i && text[i] != '\n'
                i = nextind(text, i)
            end
            adjacent = false
            prev_word = ""
            continue
        elseif startswith(sub, "\"\"\"")
            i = _rk_skip_delimited(text, i, last_i, "\"\"\"")
            i == 0 && return String(text)
            prev_kind = :value
            prev_word = ""
            adjacent = true
            continue
        elseif c == '"'
            i = _rk_skip_delimited(text, i, last_i, "\"")
            i == 0 && return String(text)
            prev_kind = :value
            prev_word = ""
            adjacent = true
            continue
        elseif startswith(sub, "```")
            i = _rk_skip_delimited(text, i, last_i, "```")
            i == 0 && return String(text)
            prev_kind = :value
            prev_word = ""
            adjacent = true
            continue
        elseif c == '`'
            i = _rk_skip_delimited(text, i, last_i, "`")
            i == 0 && return String(text)
            prev_kind = :value
            prev_word = ""
            adjacent = true
            continue
        elseif c == '\''
            if prev_kind === :value && adjacent
                i = nextind(text, i)
            else
                i = _rk_skip_delimited(text, i, last_i, "'")
                i == 0 && return String(text)
            end
            prev_kind = :value
            prev_word = ""
            adjacent = true
            continue
        elseif c == '('
            push!(stack, (:paren, i, false))
            prev_kind = :start
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
            continue
        elseif c == '['
            kind = (prev_kind === :value && adjacent) ? :index_bracket : :array_bracket
            push!(stack, (kind, i, false))
            prev_kind = :start
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
            continue
        elseif c == '{'
            push!(stack, (:brace, i, false))
            prev_kind = :start
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
            continue
        elseif c == ')'
            (!isempty(stack) && stack[end][1] === :paren) || return String(text)
            pop!(stack)
            prev_kind = :value
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
            continue
        elseif c == ']'
            (!isempty(stack) && stack[end][1] in (:array_bracket, :index_bracket)) ||
                return String(text)
            pop!(stack)
            prev_kind = :value
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
            continue
        elseif c == '}'
            (!isempty(stack) && stack[end][1] === :brace) || return String(text)
            pop!(stack)
            prev_kind = :value
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
            continue
        elseif c == '.'
            if startswith(sub, "...")
                i = nextind(text, i, 3)
                prev_kind = :start
            elseif startswith(sub, "..")
                i = nextind(text, i, 2)
                prev_kind = :start
            else
                i = nextind(text, i)
                prev_kind = :dot
            end
            prev_word = ""
            adjacent = true
            continue
        elseif c == ':'
            if startswith(sub, "::")
                i = nextind(text, i, 2)
                prev_kind = :start
            else
                prev_kind = (prev_kind === :value && adjacent) ? :start : :colon
                i = nextind(text, i)
            end
            prev_word = ""
            adjacent = true
            continue
        elseif c == '@'
            prev_kind = :at
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
            continue
        elseif isdigit(c)
            j = nextind(text, i)
            if c == '0' && j <= last_i && text[j] in ('x', 'X', 'b', 'B', 'o', 'O')
                base_ch = text[j]
                j = nextind(text, j)
                while j <= last_i && (isxdigit(text[j]) || text[j] == '_')
                    j = nextind(text, j)
                end
                if base_ch in ('x', 'X') && j <= last_i && text[j] in ('p', 'P')
                    k = nextind(text, j)
                    k <= last_i && text[k] in ('+', '-') && (k = nextind(text, k))
                    if k <= last_i && isdigit(text[k])
                        j = k
                        while j <= last_i && (isdigit(text[j]) || text[j] == '_')
                            j = nextind(text, j)
                        end
                    end
                end
            else
                while j <= last_i && (isdigit(text[j]) || text[j] == '_')
                    j = nextind(text, j)
                end
                if j <= last_i && text[j] == '.'
                    k = nextind(text, j)
                    if k <= last_i && isdigit(text[k])
                        j = k
                        while j <= last_i && (isdigit(text[j]) || text[j] == '_')
                            j = nextind(text, j)
                        end
                    end
                end
                if j <= last_i && text[j] in ('e', 'E', 'f')
                    k = nextind(text, j)
                    k <= last_i && text[k] in ('+', '-') && (k = nextind(text, k))
                    if k <= last_i && isdigit(text[k])
                        j = k
                        while j <= last_i && (isdigit(text[j]) || text[j] == '_')
                            j = nextind(text, j)
                        end
                    end
                end
            end
            i = j
            prev_kind = :value
            prev_word = ""
            adjacent = true
            continue
        elseif _rk_is_ident_start(c)
            word_start = i
            j = nextind(text, i)
            while j <= last_i && _rk_is_ident_cont(text[j])
                j = nextind(text, j)
            end
            word_end = prevind(text, j)
            word = SubString(text, word_start, word_end)
            was_at = prev_kind === :at && adjacent
            is_keyword = !(prev_kind === :dot || was_at ||
                (prev_kind === :colon && adjacent))
            if is_keyword
                if word == "function"
                    push!(stack, (:function, word_start, false))
                    prev_kind = :start
                elseif word in ("while", "let", "try", "quote", "do", "struct", "macro",
                        "module", "baremodule")
                    push!(stack, (:block, word_start, false))
                    prev_kind = :start
                elseif word == "type" && (prev_word == "abstract" || prev_word == "primitive")
                    push!(stack, (:block, word_start, false))
                    prev_kind = :start
                elseif word == "begin"
                    if _rk_in_index_bracket(stack)
                        prev_kind = :value
                    else
                        push!(stack, (:block, word_start, false))
                        prev_kind = :start
                    end
                elseif word == "for"
                    if !isempty(stack) &&
                            stack[end][1] in (:paren, :array_bracket, :index_bracket) &&
                            (stack[end][3] || prev_kind === :value)
                        k, s, _ = stack[end]
                        stack[end] = (k, s, true)
                    else
                        push!(stack, (:block, word_start, false))
                    end
                    prev_kind = :start
                elseif word == "if"
                    if !(!isempty(stack) &&
                            stack[end][1] in (:paren, :array_bracket, :index_bracket) &&
                            stack[end][3])
                        push!(stack, (:block, word_start, false))
                    end
                    prev_kind = :start
                elseif word == "end"
                    if _rk_in_index_bracket(stack)
                        prev_kind = :value
                    else
                        (!isempty(stack) && stack[end][1] in (:block, :function)) ||
                            return String(text)
                        kind, fn_start, _ = pop!(stack)
                        if kind === :function && j <= last_i &&
                                (text[j] == '(' || startswith(SubString(text, j), ".("))
                            push!(spans, (fn_start, word_end))
                        end
                        prev_kind = :value
                    end
                elseif word in ("else", "elseif", "catch", "finally", "return", "in", "isa",
                        "where", "local", "global", "const", "export", "import", "using",
                        "abstract", "primitive", "mutable")
                    prev_kind = :start
                else
                    prev_kind = :value
                end
            else
                prev_kind = was_at ? :start : :value
            end
            prev_word = is_keyword ? String(word) : ""
            adjacent = true
            i = j
            continue
        else
            prev_kind = :start
            prev_word = ""
            adjacent = true
            i = nextind(text, i)
        end
    end
    (isempty(spans) || !isempty(stack)) && return String(text)
    open_set = Set{Int}(first.(spans))
    close_set = Set{Int}(last.(spans))
    io = IOBuffer()
    i = firstindex(text)
    while i <= last_i
        i in open_set && write(io, '(')
        write(io, text[i])
        i in close_set && write(io, ')')
        i = nextind(text, i)
    end
    String(take!(io))
end

function _rk_parse_declaration(text::AbstractString, sentinel::String)
    replaced = _rk_declaration_parse_text(text, sentinel)
    parsed = try
        Meta.parseall(replaced)
    catch
        return nothing
    end
    if _rk_ast_has_error(parsed)
        wrapped = _rk_parenthesize_inline_functions(replaced)
        wrapped == replaced && return nothing
        parsed = try
            Meta.parseall(wrapped)
        catch
            return nothing
        end
        _rk_ast_has_error(parsed) && return nothing
    end
    _rk_declaration_normalize(parsed)
end

_rk_ast_has_error(_x) = false
_rk_ast_has_error(x::Expr) = x.head in (:error, :incomplete) || any(_rk_ast_has_error, x.args)

_rk_declaration_normalize(x) = x
function _rk_declaration_normalize(x::Expr)
    if x.head === :macrocall
        args = Any[x.args[1]]
        if length(x.args) >= 2
            push!(args, x.args[2] isa LineNumberNode ? LineNumberNode(0) :
                _rk_declaration_normalize(x.args[2]))
        end
        for i in 3:length(x.args)
            push!(args, _rk_declaration_normalize(x.args[i]))
        end
        return Expr(:macrocall, args...)
    elseif x.head in (:toplevel, :block)
        return Expr(x.head, Any[_rk_declaration_normalize(a)
            for a in x.args if !(a isa LineNumberNode)]...)
    end
    Expr(x.head, Any[_rk_declaration_normalize(a) for a in x.args]...)
end

function _rk_call_parts(x)
    x isa Expr || return nothing
    if x.head === :call && !isempty(x.args)
        callee = x.args[1]
        callee isa Symbol && (callee in (:~, :.~) || Base.isoperator(callee)) && return nothing
        return (callee, x.args[2:end], false)
    elseif x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple)
        return (x.args[1], x.args[2].args, true)
    end
    nothing
end

function _rk_split_call_args(raw)
    pos = Any[]
    kws = Dict{Symbol,Any}()
    for arg in raw
        if Meta.isexpr(arg, :parameters)
            for item in arg.args
                Meta.isexpr(item, :kw, 2) && item.args[1] isa Symbol || return nothing
                haskey(kws, item.args[1]) && return nothing
                kws[item.args[1]] = item.args[2]
            end
        elseif Meta.isexpr(arg, :kw, 2) && arg.args[1] isa Symbol
            haskey(kws, arg.args[1]) && return nothing
            kws[arg.args[1]] = arg.args[2]
        else
            push!(pos, arg)
        end
    end
    (pos, kws)
end

function _rk_rebuild_call(callee, pos, kws::Vector{Pair{Symbol,Any}}, dotted::Bool)
    raw = Any[]
    isempty(kws) || push!(raw, Expr(:parameters, (Expr(:kw, k, v) for (k, v) in kws)...))
    append!(raw, pos)
    dotted ? Expr(:., callee, Expr(:tuple, raw...)) : Expr(:call, callee, raw...)
end

# A 0.2 `@plate` cell stored a typed latent (`T::shares(tot) ~ ...` or
# `theta ~ Dirichlet(...)`) with internal `_brm_bijection`/`_brm_total`
# keywords. Resugar it to the authored form that 0.3 prints.
function _rk_resugar_stored_bijection(ex::Expr)
    Meta.isexpr(ex, :call, 3) && ex.args[1] in (:~, :.~) || return ex
    op, lhs, law = ex.args[1], ex.args[2], ex.args[3]
    parts = _rk_call_parts(law)
    parts === nothing && return ex
    callee, raw, dotted = parts
    split = _rk_split_call_args(raw)
    split === nothing && return ex
    pos, kws = split
    haskey(kws, :_brm_bijection) || return ex
    bijection = kws[:_brm_bijection]
    bijection = bijection isa QuoteNode ? bijection.value : bijection
    bijection in (:shares, :simplex, :stick_simplex) || return ex
    total = get(kws, :_brm_total, nothing)
    bijection === :shares && total === nothing && return ex
    kept = Pair{Symbol,Any}[k => v for (k, v) in kws if !(k in (:_brm_bijection, :_brm_total))]
    stripped = _rk_rebuild_call(callee, pos, kept, dotted)
    _brm_is_simplex_bijection(bijection) && return Expr(:call, op, lhs, stripped)
    Expr(:call, op, Expr(:(::), lhs, Expr(:call, :shares, total)), stripped)
end

_rk_callee_leaf_symbol(s::Symbol) = s
_rk_callee_leaf_symbol(x::Expr) =
    x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode &&
        x.args[2].value isa Symbol ? x.args[2].value : nothing
_rk_callee_leaf_symbol(_x) = nothing

function _rk_callee_root_module(x::Expr)
    cur = x
    while Meta.isexpr(cur, :., 2)
        cur = cur.args[1]
    end
    cur isa Symbol ? cur : nothing
end
_rk_callee_root_module(_x) = nothing

function _rk_explicit_dot_callable(callee)
    name = _rk_callee_leaf_symbol(callee)
    name === nothing && return false
    if callee isa Expr
        root = _rk_callee_root_module(callee)
        root in _BRM_JULIA_LIBRARIES || root in (:Distributions, :BayesianRegressionModels) ||
            return false
    end
    (name in values(_RK_DERIVED_MATH) || name in _RK_EXPLICIT_CELL_BUILTINS ||
        _brm_prior_constructor(_brm_export_binding(name))) && return true
    for mod in (Base, Statistics, LogExpFunctions, StatsFuns, SpecialFunctions,
            Distributions, @__MODULE__)
        isdefined(mod, name) || continue
        val = getfield(mod, name)
        (_brm_is_julia_library(val) || val isa Type{<:Distributions.Distribution}) &&
            return true
    end
    false
end

function _rk_is_column_vector_type(T)
    T isa Symbol && return T in _RK_EXPLICIT_COLUMN_TYPES
    Meta.isexpr(T, :curly) && !isempty(T.args) &&
        T.args[1] in (:ExprColumn, :NamedColumn, :DataColumn, :Union)
end

function _rk_stored_list_elements(sto; allow_tuple::Bool=false)
    Meta.isexpr(sto, :vect) && return sto.args
    allow_tuple && Meta.isexpr(sto, :tuple) && return sto.args
    Meta.isexpr(sto, :ref) && !isempty(sto.args) && _rk_is_column_vector_type(sto.args[1]) &&
        return sto.args[2:end]
    nothing
end

function _rk_is_declared_array_lhs(lhs)
    target = Meta.isexpr(lhs, :call, 2) && lhs.args[1] in (:eachrow, :eachcol) ?
        lhs.args[2] : lhs
    Meta.isexpr(target, :ref) && length(target.args) >= 2 &&
        any(arg -> Meta.isexpr(arg, :call, 3) && arg.args[1] === :(:), target.args[2:end])
end

function _rk_peel_left_spine(ex, op::Symbol, dot_op::Symbol, target_len::Int)
    Meta.isexpr(ex, :call) && length(ex.args) >= 3 && ex.args[1] in (op, dot_op) ||
        return nothing
    operands = Any[ex.args[2:end]...]
    while length(operands) < target_len
        head = first(operands)
        Meta.isexpr(head, :call) && length(head.args) >= 3 && head.args[1] in (op, dot_op) ||
            break
        operands = vcat(Any[head.args[2:end]...], operands[2:end])
    end
    length(operands) == target_len ? operands : nothing
end

_rk_arg_is_law(name, i::Int) =
    (name in _RK_EXPLICIT_LAW_WRAPPERS && i == 1) ||
    (name in (:primary_censored, :double_interval_censored) && i == 2) ||
    (name === :LocationScale && i == 3) ||
    (name === :family_by && i >= 2) ||
    (name === :MixtureModel && i == 1)
_rk_arg_allow_tuple(name, i::Int) = name === :MixtureModel && i in (1, 2)

function _rk_explicit_expr(cur, sto; law::Bool=false, in_dotted_law::Bool=false,
        allow_tuple::Bool=false, stored_dotted_law::Bool=false)
    # `Ref(arg)` wrapped around a shared argument of a dotted law.
    if in_dotted_law && Meta.isexpr(cur, :call, 2) && cur.args[1] === :Ref &&
            !(Meta.isexpr(sto, :call, 2) && sto.args[1] === :Ref)
        return _rk_explicit_expr(cur.args[2], sto; law, in_dotted_law, allow_tuple,
            stored_dotted_law)
    end
    # Postfix `v'` (0.3) for `adjoint(v)` (0.2).
    if Meta.isexpr(cur, Symbol("'"), 1) && Meta.isexpr(sto, :call, 2) &&
            _rk_callee_leaf_symbol(sto.args[1]) === :adjoint
        return _rk_explicit_expr(cur.args[1], sto.args[2]; stored_dotted_law)
    end
    if cur isa QuoteNode && sto isa QuoteNode
        return _rk_explicit_expr(cur.value, sto.value; stored_dotted_law)
    end
    if !(cur isa Expr) || !(sto isa Expr)
        return typeof(cur) === typeof(sto) && isequal(cur, sto)
    end
    # Sampling statements (`~` -> `.~`, plus resugared 0.2 cell bijections).
    if Meta.isexpr(cur, :call, 3) && cur.args[1] in (:~, :.~) &&
            Meta.isexpr(sto, :call, 3) && sto.args[1] in (:~, :.~)
        sto = _rk_resugar_stored_bijection(sto)
        op_c, lhs_c, rhs_c = cur.args
        op_s, lhs_s, rhs_s = sto.args
        (op_c === op_s || (op_c === :.~ && op_s === :~)) || return false
        _rk_explicit_expr(lhs_c, lhs_s; stored_dotted_law) || return false
        # In 0.2, declared vector/matrix priors printed their element law via
        # `_brm_show_dotted`, which added dots and parens to inner operators.
        declared = op_c === :.~ && op_s === :.~ && _rk_is_declared_array_lhs(lhs_c)
        return _rk_explicit_expr(rhs_c, rhs_s; law=(op_c === :.~),
            stored_dotted_law=(stored_dotted_law || declared))
    end
    # Vector literal or `vcat.(...)` matching a vector, 0.2 typed column vector,
    # or (inside `MixtureModel`) tuple.
    if Meta.isexpr(cur, :vect)
        sto_elems = _rk_stored_list_elements(sto; allow_tuple)
        if sto_elems !== nothing && length(cur.args) == length(sto_elems)
            return all(i -> _rk_explicit_expr(cur.args[i], sto_elems[i];
                law, in_dotted_law, stored_dotted_law), eachindex(cur.args))
        end
    end
    cur_call = _rk_call_parts(cur)
    if cur_call !== nothing
        callee_c, raw_c, dotted_c = cur_call
        if dotted_c && callee_c === :vcat
            split_c = _rk_split_call_args(raw_c)
            if split_c !== nothing && isempty(split_c[2])
                sto_elems = _rk_stored_list_elements(sto; allow_tuple)
                if sto_elems !== nothing && length(split_c[1]) == length(sto_elems)
                    return all(i -> _rk_explicit_expr(split_c[1][i], sto_elems[i];
                        law, in_dotted_law=(in_dotted_law || law), stored_dotted_law),
                        eachindex(split_c[1]))
                end
            end
        end
        sto_call = _rk_call_parts(sto)
        if sto_call !== nothing
            return _rk_explicit_call_match(cur_call, sto_call; law, in_dotted_law,
                stored_dotted_law)
        end
        return false
    end
    # Operator calls (`+`/`*` left-nested chains, dotted binary/comparison/unary).
    if Meta.isexpr(cur, :call) && Meta.isexpr(sto, :call) &&
            !isempty(cur.args) && !isempty(sto.args) &&
            cur.args[1] isa Symbol && sto.args[1] isa Symbol &&
            Base.isoperator(cur.args[1]) && Base.isoperator(sto.args[1]) &&
            !any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw), cur.args) &&
            !any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw), sto.args)
        return _rk_explicit_op_match(cur, sto; stored_dotted_law)
    end
    # General structural recursion.
    cur.head === sto.head && length(cur.args) == length(sto.args) &&
        all(i -> _rk_explicit_expr(cur.args[i], sto.args[i]; stored_dotted_law),
            eachindex(cur.args))
end

function _rk_explicit_op_match(cur::Expr, sto::Expr; stored_dotted_law::Bool)
    op_c, op_s = cur.args[1], sto.args[1]
    # Unary operators (`!x` -> `.!x`, `-x` -> `.-x`, `+x` -> `.+x`).
    if length(cur.args) == 2 && length(sto.args) == 2
        ok = op_c === op_s || get(_RK_EXPLICIT_DOT_UNARY, op_c, nothing) === op_s ||
            (stored_dotted_law && get(_RK_EXPLICIT_DOT_UNARY, op_s, nothing) === op_c)
        return ok && _rk_explicit_expr(cur.args[2], sto.args[2]; stored_dotted_law)
    end
    # Left-nested `+`/`*` chains in `cur` matching n-ary `+`/`*` in `sto`.
    if op_s in (:+, :*) && length(sto.args) >= 4
        dot_op = op_s === :+ ? :.+ : :.*
        operands = _rk_peel_left_spine(cur, op_s, dot_op, length(sto.args) - 1)
        if operands !== nothing
            return all(i -> _rk_explicit_expr(operands[i], sto.args[i + 1]; stored_dotted_law),
                eachindex(operands))
        end
        return false
    end
    if stored_dotted_law && op_c in (:+, :*) && length(cur.args) >= 4
        dot_op = op_c === :+ ? :.+ : :.*
        operands = _rk_peel_left_spine(sto, op_c, dot_op, length(cur.args) - 1)
        if operands !== nothing
            return all(i -> _rk_explicit_expr(cur.args[i + 1], operands[i]; stored_dotted_law),
                eachindex(operands))
        end
        return false
    end
    # Binary / comparison operators.
    if length(cur.args) == length(sto.args) && length(cur.args) >= 3
        ok = op_c === op_s || get(_RK_EXPLICIT_DOT_BINOPS, op_c, nothing) === op_s ||
            (stored_dotted_law && get(_RK_EXPLICIT_DOT_BINOPS, op_s, nothing) === op_c)
        return ok && all(i -> _rk_explicit_expr(cur.args[i], sto.args[i]; stored_dotted_law),
            2:length(cur.args))
    end
    false
end

function _rk_explicit_call_match(cur_call, sto_call; law::Bool, in_dotted_law::Bool,
        stored_dotted_law::Bool)
    callee_c, raw_c, dotted_c = cur_call
    callee_s, raw_s, dotted_s = sto_call
    if Meta.isexpr(callee_c, :function, 2) && Meta.isexpr(callee_s, :function, 2)
        dotted_c == dotted_s || return false
        callee_c.args[1] == callee_s.args[1] || return false
        _rk_explicit_expr(callee_c.args[2], callee_s.args[2]) || return false
    else
        callee_c == callee_s || return false
        if dotted_c && !dotted_s
            law || _rk_explicit_dot_callable(callee_c) || return false
        elseif !dotted_c && dotted_s
            stored_dotted_law || return false
        end
    end
    split_c = _rk_split_call_args(raw_c)
    split_s = _rk_split_call_args(raw_s)
    if split_c === nothing || split_s === nothing
        return length(raw_c) == length(raw_s) &&
            all(i -> _rk_explicit_expr(raw_c[i], raw_s[i]; stored_dotted_law),
                eachindex(raw_c))
    end
    pos_c, kws_c = split_c
    pos_s, kws_s = split_s
    name = _rk_callee_leaf_symbol(callee_c)
    child_in_dotted = dotted_c && (law || name in _RK_EXPLICIT_CELL_BUILTINS ||
        (name !== nothing && _brm_prior_constructor(_brm_export_binding(name))))
    # Positional per-row bounds matching 0.2 keyword bounds in dotted laws.
    if dotted_c
        if name in _RK_EXPLICIT_BOUND_WRAPPERS && length(pos_c) == 3 && isempty(kws_c) &&
                length(pos_s) == 1 && !isempty(kws_s) &&
                all(k -> k in (:lower, :upper), keys(kws_s))
            return _rk_explicit_expr(pos_c[1], pos_s[1]; law=true, in_dotted_law=true,
                    stored_dotted_law) &&
                _rk_explicit_expr(pos_c[2], get(kws_s, :lower, :nothing);
                    in_dotted_law=true, stored_dotted_law) &&
                _rk_explicit_expr(pos_c[3], get(kws_s, :upper, :nothing);
                    in_dotted_law=true, stored_dotted_law)
        elseif name in _RK_EXPLICIT_UPPER_WRAPPERS && length(pos_c) == 2 && isempty(kws_c) &&
                length(pos_s) == 1 && length(kws_s) == 1 && haskey(kws_s, :upper)
            return _rk_explicit_expr(pos_c[1], pos_s[1]; law=true, in_dotted_law=true,
                    stored_dotted_law) &&
                _rk_explicit_expr(pos_c[2], kws_s[:upper]; in_dotted_law=true,
                    stored_dotted_law)
        elseif name === :Ordinal && length(pos_c) == 5 &&
                !haskey(kws_c, :discrimination) && haskey(kws_s, :discrimination) &&
                length(pos_s) in (3, 4)
            rem_s = Dict{Symbol,Any}(k => v for (k, v) in kws_s if k !== :discrimination)
            keys(kws_c) == keys(rem_s) || return false
            all(i -> _rk_explicit_expr(pos_c[i], pos_s[i]; in_dotted_law=true,
                stored_dotted_law), 1:3) || return false
            if length(pos_s) == 3
                pos_c[4] === :nothing || return false
            else
                _rk_explicit_expr(pos_c[4], pos_s[4]; in_dotted_law=true,
                    stored_dotted_law) || return false
            end
            _rk_explicit_expr(pos_c[5], kws_s[:discrimination]; in_dotted_law=true,
                stored_dotted_law) || return false
            return all(k -> _rk_explicit_expr(kws_c[k], rem_s[k]; in_dotted_law=true,
                stored_dotted_law), keys(kws_c))
        elseif name === :double_interval_censored && 2 <= length(pos_c) <= 5 &&
                length(pos_s) == 1 && !isempty(kws_s) &&
                all(k -> k in _BRM_DOUBLE_INTERVAL_CENSORED_SLOTS, keys(kws_s)) &&
                all(k -> k in _BRM_DOUBLE_INTERVAL_CENSORED_SLOTS, keys(kws_c))
            slots = _BRM_DOUBLE_INTERVAL_CENSORED_SLOTS
            n_pos = length(pos_c) - 1
            any(i -> haskey(kws_c, slots[i]), 1:n_pos) && return false
            _rk_explicit_expr(pos_c[1], pos_s[1]; law=true, in_dotted_law=true,
                stored_dotted_law) || return false
            for i in 1:n_pos
                slot = slots[i]
                _rk_explicit_expr(pos_c[i + 1], get(kws_s, slot, :nothing);
                    law=(slot === :primary_event), in_dotted_law=true,
                    stored_dotted_law) || return false
            end
            for i in (n_pos + 1):length(slots)
                slot = slots[i]
                haskey(kws_c, slot) == haskey(kws_s, slot) || return false
                haskey(kws_c, slot) || continue
                _rk_explicit_expr(kws_c[slot], kws_s[slot];
                    law=(slot === :primary_event), in_dotted_law=true,
                    stored_dotted_law) || return false
            end
            return true
        end
    end
    length(pos_c) == length(pos_s) && keys(kws_c) == keys(kws_s) || return false
    all(i -> _rk_explicit_expr(pos_c[i], pos_s[i];
        law=_rk_arg_is_law(name, i), in_dotted_law=child_in_dotted,
        allow_tuple=_rk_arg_allow_tuple(name, i), stored_dotted_law),
        eachindex(pos_c)) &&
    all(k -> _rk_explicit_expr(kws_c[k], kws_s[k];
        law=(name === :double_interval_censored && k === :primary_event),
        in_dotted_law=child_in_dotted, stored_dotted_law), keys(kws_c))
end

# Before it binds the program, the planner validates each MvNormal law
# and sizes its vector. Read its frozen arguments under the names the
# stored program actually used, including fresh names for Gaussian
# arguments. This also covers earlier states and leaves the state intact.
Base.@nospecializeinfer function _rk_replay_prior_arguments(state, @nospecialize(retained),
        collections)
    # Resolve only the saved law arguments. The full program check below
    # still compares the model and the inputs in the fitted spelling.
    arguments = Dict{Tuple{Symbol,Symbol},Any}()
    # Even without a frozen value, a prior can have a literal scale or a
    # checked input in the saved program.
    has_values = !isempty(retained) || any(line -> occursin(" = [", line) ||
        occursin("prior_input_", line), state.program)
    definitions = Dict{Symbol,Any}()
    statements = Any[]
    for line in state.program
        # Older programs held an indirect predictor input as a checked
        # prior array. A computed column can appear here without a raw
        # field in state.scalars. Preserve the input and its value check.
        if startswith(line, "input: prior_input_")
            name = _rk_program_line_name(line)
            name === nothing && continue
            arguments[(:prior_input, Symbol(chopprefix(name, "prior_input_")))] = true
        elseif !has_values
            continue
        elseif startswith(line, "definition: ") && occursin('~', line)
            definition = Meta.parse(chopprefix(line, "definition: "); raise=false)
            Meta.isexpr(definition, :(=), 2) &&
                _rk_definition_name(definition) isa Symbol || continue
            part = _rk_definition_parts(definition)
            definitions[part.name] = part
        elseif startswith(line, "statement: ") && (occursin('~', line) || occursin(" = [", line))
            push!(statements, Meta.parse(chopprefix(line, "statement: "); raise=false))
        end
    end
    has_values && _rk_scoped_prior_arguments!(arguments, statements, definitions, retained, "",
        collections)
    isempty(arguments) ? state.fits : merge(state.fits, arguments)
end

# Fitted values are hoisted out of components. Follow the saved call's
# arguments back into the body, under the same path as _brm_component_replay_scope.
Base.@nospecializeinfer function _rk_scoped_prior_arguments!(arguments, statements, definitions,
        @nospecialize(retained), prefix, collections)
    # Earlier Diagonal(v) priors stored literal standard deviations.
    literals = Set{Symbol}()
    for stmt in statements
        Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol || continue
        name, value = stmt.args
        Meta.isexpr(value, :vect) && push!(literals, name)
        # In a component an older checked input was a formal argument,
        # read under its local name even when the caller renamed it.
        isempty(prefix) && continue
        Meta.isexpr(value, :call, 2) && first(value.args) === :copy || continue
        startswith(string(name), "prior_") || continue
        source = Symbol(chopprefix(string(name), "prior_"))
        last(value.args) === _rk_prior_array_input(source) &&
            (arguments[(:prior_input, Symbol(prefix, source))] = true)
    end
    for stmt in statements
        Meta.isexpr(stmt, :call, 3) || continue
        op, lhs, law = stmt.args
        op in (:~, :.~) && Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol || continue
        call = _rk_call_parts(law)
        call === nothing && continue
        family, args, _ = call
        family in (:MvNormal, :Normal) && length(args) == 2 || continue
        target = Symbol(prefix, lhs.args[1])
        if family === :Normal && args[2] isa Symbol && args[2] in literals
            arguments[(:literal_prior_scale, target)] = true
        end
        for (tag, arg) in zip((:mvnormal_mean, :mvnormal_scale), args)
            arg isa Symbol && haskey(retained, arg) || continue
            arguments[(tag, target)] = retained[arg]
        end
    end
    isempty(definitions) && return nothing
    calls = Tuple{Any,Expr}[]
    for stmt in statements
        _rk_law_calls!(calls, stmt)
    end
    for (lhs, rhs) in calls
        callee = first(rhs.args)
        # A definition cannot call itself in a valid program. Exclude it
        # while following this path, then allow another call to the same body.
        part = pop!(definitions, callee, nothing)
        part === nothing && continue
        body = _brm_source_statements!(Any[], part.statements)
        if lhs isa Symbol
            inputs = _rk_component_prior_inputs(retained, part.parameters, rhs)
            _rk_scoped_prior_arguments!(arguments, body, definitions, inputs,
                string(prefix, lhs, "."), collections)
        elseif Meta.isexpr(lhs, :ref, 2)
            # A collection shares one body. Its axis gives the members even
            # when all scales were saved as literals in that body.
            target, index = lhs.args
            for axis in collections
                !isempty(axis.path) && last(axis.path) === target || continue
                for i in eachindex(axis)
                    inputs = _rk_component_prior_inputs(retained, part.parameters, rhs, index, i)
                    _rk_scoped_prior_arguments!(arguments, body, definitions, inputs,
                        string(prefix, target, ".", i, "."), collections)
                end
            end
        end
        definitions[callee] = part
    end
    nothing
end

# An indexed actual supplies one value per member. A plain vector
# argument is still a whole vector in every call.
Base.@nospecializeinfer function _rk_component_prior_inputs(@nospecialize(retained),
        parameters, rhs, index=nothing, position=nothing)
    inputs = Dict{Symbol,Any}()
    for (formal, arg) in zip(parameters, rhs.args[2:end])
        formal isa Symbol || continue
        if arg isa Symbol && haskey(retained, arg)
            inputs[formal] = retained[arg]
        elseif index !== nothing && Meta.isexpr(arg, :ref, 2) &&
                arg.args[2] === index && arg.args[1] isa Symbol && haskey(retained, arg.args[1])
            inputs[formal] = retained[arg.args[1]][position]
        end
    end
    inputs
end

# No replay of a legacy state should silently score a marked observation,
# even if the caller asks to refit preprocessing on the new data.
Base.@nospecializeinfer function _rk_check_saved_responses(state::BRMFittedState,
        @nospecialize(data), prefix)
    for name in state.held_out
        _brm_df_has_column(data, name) && throw(ArgumentError(
            "$prefix: the saved fit marked `$name` with `held_out`. Omit that column " *
            "from the replay design to redraw it, or export the original full fit again."))
    end
end

# The plan of `new_data` under the exported fits alone, as `reprocess` plans it
# under the training data: every Julia-side fit and `constant(...)` value comes
# from `state`, the fit-role inputs bind the replay data's own values (a
# frozen binding replaces them with `state.fitted`), and the emitted program
# must be the fit's. `template` is the model on any data (`builder(new_data)`).
Base.@nospecializeinfer function _rk_fitted_replay_plan(@nospecialize(template::BRMI),
        @nospecialize(new_data), state::BRMFittedState; @nospecialize(resample_groups=()),
        prefix="RK data-free replay",
        @nospecialize(record=nothing), @nospecialize(inactive=nothing), joined::Bool=false)
    state_version = _rk_fitted_state_version(state)
    if state.format != _BRM_FITTED_STATE_FORMAT
        current_ver = pkgversion(@__MODULE__)
        summary = current_ver === nothing ?
            "The fitted state uses format $(state.format), which this version does not read." :
            "The fitted state uses format $(state.format), which BayesianRegressionModels $current_ver does not read."
        message = "$prefix: a format-$(state.format) fitted state; this BRM reads format " *
            "$_BRM_FITTED_STATE_FORMAT, so export it again from the fit"
        _brm_replay_error(:version_mismatch, summary, message; state_version)
    end
    declaration = _brm_declaration_text(template)
    stored = _brm_stable_declaration(state.declaration)
    if !(declaration == stored || _rk_explicit_declaration(declaration, stored))
        summary = "The fitted state was exported from a different model."
        detail = "fitted: $(state.declaration)\nreplay: $declaration"
        message = "$prefix: the fitted state was exported from another model:\n" *
            "  fitted: $(state.declaration)\n  replay: $declaration"
        _brm_replay_error(:model_mismatch, summary, message;
            fitted=state.declaration, replay=declaration, detail, state_version)
    end
    groups = _rk_resample_group_set(template, resample_groups; prefix, state)
    _rk_refuse_grouped_hsgp_resample(template, groups; prefix)
    unknown = setdiff(groups, keys(state.columns))
    isempty(unknown) || error(
        "$prefix: `resample_groups` names $(sort!(collect(unknown))), which " *
        "is not a data column of the fitted model")
    _rk_check_saved_responses(state, new_data, prefix)
    # Earlier format-2 records could include scalar outcomes in `scalars`.
    # Mark omitted responses after applying those defaults, as on a live fit.
    absent = _rk_omitted_scalars(state.scalars, new_data)
    for name in state.responses
        haskey(state.columns, name) && !_brm_df_has_column(new_data, name) &&
            (absent[name] = _BRMAbsentResponse{state.columns[name]}(name))
    end
    for ((tag, name), T) in state.fits
        tag === :omitted_response && (absent[name] = _BRMAbsentResponse{T}(name, true))
    end
    training = merge(state.scalars, _rk_kept_joint_groups(template, state, groups))
    resolved = _rk_fitted_optional_priors(template, state, training, groups)
    rebound = _brm_rebind_brmi(_rk_declare_scalars(resolved, state.scalars),
        _BRMReplayData(new_data, absent))
    # Earlier partial exports lack the element type of an omitted response.
    # Refuse a new data binding for it. Some response names are internal
    # likelihood inputs, so check the rebound model before refusing.
    for name in state.responses
        haskey(state.columns, name) && continue
        haskey(state.fits, (:omitted_response, name)) && continue
        _brm_df_has_column(new_data, name) || continue
        haskey(_rk_training_columns(rebound), name) || continue
        _brm_replay_error(:version_mismatch,
            "The saved fit lacks a record of response `$name` and must be exported again.",
            "$prefix cannot bind `$name` because the saved fit has no " *
            "record of that response column. Reopen without `$name` and export " *
            "the fitted state again with `brm_fitted_state`.";
            state_version)
    end
    retained = _rk_frozen_subset(state, _rk_resampled_fit_inputs(state, groups))
    fits = _rk_replay_prior_arguments(state, retained.values, _brm_collection_axes(rebound))
    frozen = _BRMFrozenReplay(training, groups, fits, record)
    # Planned through a value, not a closure over the model (`_RKFrozenPlanning`).
    planning = _RKFrozenPlanning(rebound, state.constants, nothing,
        something(inactive, ()))
    # A fit with non-centred completions (`RKBRMI(brmi; completions)`) wrote them
    # so; the state does not record the choice, its program does.
    completions = _rk_stored_completion_mode(state.program,
        () -> _rk_value_completions(_brm_with_frozen_replay(planning, frozen)))
    extend = completions === :centered ? nothing : (completions, nothing)
    planning = _RKFrozenPlanning(rebound, state.constants, extend,
        something(inactive, ()))
    # Keep the zero point of the stored fit. The earlier per-axis graph
    # also substituted the anchor into an already clamped row. This selects
    # a candidate only: the whole program must still match below.
    older_smooth = _rk_older_smooth_program(state.program)
    clamp_anchor = older_smooth || any(state.program) do line
        startswith(line, "definition: ") && occursin("(at_anchor, anchor_omega2)", line) &&
            occursin("clamp.(transpose(anchor), transpose(lower), transpose(upper))", line)
    end
    replan() = task_local_storage(_RK_LEGACY_CLAMPED_ANCHOR, clamp_anchor) do
        _brm_with_frozen_replay(planning, frozen)
    end
    # A state of the smooth-term spelling through 0.2.440 is planned in that
    # spelling first: its plan names the terms as the state's fits do
    # (src/rk_smooth_replay.jl).
    older_plan = ids = nothing
    if older_smooth
        older_plan, ids = _rk_recording_smooth_ids(() -> _rk_with_legacy_smooth(replan))
        plan, _ = _rk_with_older_smooth_ids(replan, ids)
    else
        plan = replan()
    end
    documentation = brm_documentation(template)
    records = Any[]
    emitted = _rk_emit_ast(plan; documentation, coordinates=records)
    # The roles RKPPL finds in a candidate program, lowered once with the state's
    # fitted values. A program of another spelling than the state's does not
    # define the names those values freeze, or reads a value the state does not
    # hold, so it has no roles to read here.
    known_roles = IdDict{Any,Any}()
    roles(candidate, candidate_plan) = get!(known_roles, candidate) do
        _rk_defines_frozen(candidate, retained) &&
            _rk_reads_only_held(candidate, candidate_plan, state) ?
            _rk_emitted_roles(candidate, candidate_plan, retained) : nothing
    end
    # The model stated whole, in this spelling or an earlier one, is the stored
    # program of a fit that observed every response.
    recognised = _rk_check_fitted_state(state, plan, emitted, documentation; prefix,
        replan, older_plan, roles, refuse=false)
    # A fit states the blocks of the predictors it fits apart from those of the
    # predictors it does not (`_rk_split_predictors`). The state does not record
    # which those were; its program does. When the model stated whole is not the
    # stored program, the roles RKPPL finds in it decide, as they did for the fit.
    # A state whose values this program does not define is of another spelling
    # or another model: it has no roles to read, and the check below refuses it.
    found = recognised === nothing && inactive === nothing ? roles(emitted, plan) : nothing
    whole = (plan, emitted)
    if found !== nothing
        decision = _rk_split_predictors(plan, found, emitted)
        if !isempty(decision)
            planning = _RKFrozenPlanning(rebound, state.constants, extend, decision)
            plan = older_plan === nothing ? replan() :
                first(_rk_with_older_smooth_ids(replan, ids))
            empty!(records)
            emitted = _rk_emit_ast(plan; documentation, coordinates=records)
        end
    end
    state = recognised === nothing ? _rk_check_fitted_state(state, plan, emitted,
        documentation; prefix, replan, older_plan, roles) : recognised
    if stored != declaration
        state = BRMFittedState((name === :declaration ? declaration : getfield(state, name)
            for name in fieldnames(BRMFittedState))...)
    end
    # The state is this model's. `joined` asks for the model stated whole.
    joined && ((plan, emitted) = whole)
    _rk_check_replay_priors(emitted, plan, state.scalars, new_data; prefix, state_version)
    _rk_check_replay_terms(plan, groups; prefix)
    _rk_check_replay_groupings(plan, groups; prefix)
    _rk_check_member_replay_groups(template, records, state.fitted.values, new_data, groups; prefix)
    plan, emitted, state, _RKReplayRows(rebound, state.constants,
        _BRMFrozenReplay(training, groups, fits, nothing))
end

# The completion parametrization a stored program was written in, as
# `RKBRMI(brmi; completions)` takes it: the `mi` sources whose standardized draws
# (`z_mis`, or `z_free` / `z_shares` with group totals) its overlay declares
# (`<source>.z_mis[…] .~ …`, law era 1 or later) or the definition its
# `<source> ~ callee(…)` statement calls does (a completion no era states as
# its law). `completions()` lists the model's completions; it is planned only
# when the program draws such a coordinate at all. The replay's whole-program
# comparison still decides whether the state is this model's.
const _RK_STANDARDIZED_DRAWS = r"\b(z_mis|z_free|z_shares)\b"
function _rk_stored_completion_mode(program, completions)
    any(line -> occursin(_RK_STANDARDIZED_DRAWS, line), program) || return :centered
    planned = completions()
    sources = Symbol[c.source for c in planned]
    callees = Dict{Symbol,Symbol}()
    for line in program
        startswith(line, "statement: ") || continue
        statement = Meta.parse(line[ncodeunits("statement: ")+1:end]; raise=false)
        Meta.isexpr(statement, :call, 3) && statement.args[1] === :~ &&
            statement.args[2] in sources && Meta.isexpr(statement.args[3], :call) &&
            statement.args[3].args[1] isa Symbol &&
            (callees[statement.args[2]] = statement.args[3].args[1])
    end
    noncentered = filter(sources) do source
        callee = get(callees, source, nothing)
        any(program) do line
            startswith(line, "overlay: $source.") &&
                occursin(_RK_STANDARDIZED_DRAWS, line) ||
            callee !== nothing && startswith(line, "definition: $callee(") &&
                occursin(_RK_STANDARDIZED_DRAWS, line)
        end
    end
    isempty(noncentered) && return :centered
    # The free entries of a non-centered completion with group totals keep
    # their law as written when the fit does not sample them
    # (`_rk_written_completions`): the program then states them under their law
    # where it would draw their standardized `z_free`.
    written = filter(noncentered) do source
        c = planned[findfirst(==(source), sources)]
        c.totals !== nothing && c.free_weights !== nothing || return false
        callee = get(callees, source, nothing)
        !any(program) do line
            (startswith(line, "overlay: $source.") ||
                callee !== nothing && startswith(line, "definition: $callee(")) &&
                occursin(r"\bz_free\b", line)
        end
    end
    isempty(written) || return _RKCompletionRequest(Tuple(noncentered), Tuple(written))
    length(noncentered) == length(sources) ? :noncentered : Tuple(noncentered)
end

# A stored program that is not the current one may be an older spelling of it,
# which BRM emits again only to compare it whole with the stored program
# (`_rk_recognised_fitted_state`). The smooth-term spelling through 0.2.440
# differs in its plan too, so it is planned again (`replan`) and its state
# converted (src/rk_smooth_replay.jl).
#
# `roles(emitted, plan)` gives a candidate program's roles, for the comparison
# that leaves out its unfitted statements (`_rk_recognised_fitted_state`).
# With `refuse = false` a state no spelling recognises is `nothing`.
#
# Called only through `_rk_check_fitted_state`, itself included. Each spelling
# calls the check again, and where Julia infers those calls inside a caller, it
# infers them anew along every path the spellings nest in: 19 million frames and
# 25 minutes for the first replay of a process inside `brm_cut_family`. Behind
# the barrier the check is inferred on its own, once.
_rk_check_fitted_state(args...; kwargs...) = Base.inferencebarrier(
    _rk_checked_fitted_state)(args...; kwargs...)::Union{Nothing,BRMFittedState}
function _rk_checked_fitted_state(state, plan, emitted, documentation; prefix, replan=nothing,
        older_plan=nothing, roles=nothing, refuse::Bool=true)
    # The smooth-term spelling through 0.2.440, planned again and compared
    # whole: the converted state, or `nothing`, and beside it the comparison.
    function older_smooth()
        _rk_with_legacy_smooth() do
            older_plan === nothing && (older_plan = replan())
            # Every program of that spelling was written non-centred, before
            # BRM stated blocks as their law (0.2.451).
            older = _rk_emit_ast(older_plan; documentation, laws=nothing)
            recognised, nearer = _rk_recognised_fitted_state(state, older_plan, older,
                documentation; prefix)
            recognised === nothing ? nothing : (recognised, older_plan, older), nearer
        end
    end
    # Recognition has already updated the program in the returned state.
    # Its fitted values still belong to the original constant spelling.
    current_smooth(older) = _rk_current_smooth_state(older..., plan,
        _rk_constants_as_stored(state.program, emitted, plan),
        _rk_replay_statements(emitted, plan); prefix)
    smooth = replan !== nothing && _rk_has_smooth_terms(plan)
    # A program that defines that spelling's own graph is of no other one, and
    # each of the others costs a plan, an emission and a comparison, several
    # where the model has a plate. So it is compared first. It is still compared
    # with the others when it is not this one, for the spellings that change
    # something else besides and for the refusal (snag `rk-fitted-replay-6b2ac29c`).
    # Inside that spelling, where a carry's identity is rebuilt
    # (`_rk_older_spelling`), `plan` is of it already: nothing is converted, and
    # the comparison with `emitted` below comes first.
    smooth_nearer = nothing
    if smooth && !_rk_legacy_smooth() && _rk_older_smooth_program(state.program)
        older, smooth_nearer = older_smooth()
        older === nothing || return current_smooth(older)
    end
    recognised, closest = _rk_recognised_fitted_state(state, plan, emitted, documentation;
        prefix, roles)
    recognised === nothing || return recognised
    # An explicit call could share the generated binding. Compare the
    # entire former program before converting it, including earlier
    # spellings of its other terms.
    if !_rk_legacy_logit_binding() && "binding: logistic" in state.program
        previous = _rk_with_legacy_logit() do
            old = _rk_emit_ast(plan; documentation)
            _rk_check_fitted_state(state, plan, old, documentation;
                prefix, replan, older_plan, roles, refuse=false)
        end
        previous === nothing || return _rk_with_fitted_program(previous,
            _rk_replay_statements(emitted, plan))
    end
    # Through 0.3.0 a list of numbers was written `vcat.(a, b)` when one of them
    # was computed from a data column (`_brm_list_callable`). The saved program
    # is compared in that spelling, whole, and replays as this BRM's.
    if replan !== nothing && !_brm_row_lists() &&
            any(statement -> occursin("vcat.(", statement), state.program)
        earlier = task_local_storage(_BRM_ROW_LISTS, true) do
            previous = replan()
            old = _rk_emit_ast(previous; documentation)
            _rk_replay_statements(old, previous) == _rk_replay_statements(emitted, plan) ?
                nothing : _rk_check_fitted_state(state, previous, old, documentation;
                    prefix, replan, roles, refuse)
        end
        earlier === nothing || return _rk_with_fitted_program(earlier,
            _rk_replay_statements(emitted, plan))
    end
    # A component's prior formerly held the number of a scalar data input it
    # reads in an expression (`_rk_number_component_inputs`). The saved program is
    # compared in that spelling, whole, and replays as this BRM's. The numbers are
    # the fit's, so a design with another value is refused.
    if replan !== nothing && !_rk_number_component_inputs() && _rk_calls_components(plan)
        numbered = task_local_storage(_RK_NUMBER_COMPONENT_INPUTS, true) do
            previous = try
                replan()
            catch err
                err isa _RKMembersDiffer || rethrow()
                return nothing
            end
            old = _rk_emit_ast(previous; documentation)
            _rk_replay_statements(old, previous) == _rk_replay_statements(emitted, plan) &&
                return nothing
            _, nearer = _rk_recognised_fitted_state(state, previous, old, documentation;
                prefix, roles)
            # Such a program lists no component prior inputs either. Against a
            # design with another number it first differs where this BRM's
            # spelling does, at that prior, but by the number alone: the
            # refusal is the changed data's, not a missing input's.
            closest = _rk_closer_program(closest, nearer; shared=true)
            _rk_check_fitted_state(state, previous, old, documentation; prefix, replan,
                roles, refuse=false)
        end
        numbered === nothing || return _rk_with_fitted_program(numbered,
            _rk_replay_statements(emitted, plan))
    end
    # Earlier collection programs indexed parent margins with the fitted
    # table's row stride and omitted unread named returns. Compare the entire
    # former program before upgrading its spelling; its fit coordinates and
    # stored summaries keep their meaning.
    if replan !== nothing && !isempty(_rk_plan_kernels(plan))
        legacy = task_local_storage(_RK_LEGACY_COLLECTION_REPLAY, true) do
            previous = replan()
            old = _rk_emit_ast(previous; documentation)
            recognised, nearer = _rk_recognised_fitted_state(state, previous, old,
                documentation; prefix, roles)
            closest = _rk_closer_program(closest, nearer)
            recognised
        end
        legacy === nothing || return _rk_with_fitted_program(legacy,
            _rk_replay_statements(emitted, plan))
    end
    if smooth
        if smooth_nearer === nothing
            older, smooth_nearer = older_smooth()
            older === nothing || return current_smooth(older)
        end
        closest = _rk_closer_program(closest, smooth_nearer)
    end
    # Refuse by the spelling the saved program shares the most statements with.
    # Against this BRM's own, a program of an earlier spelling differs first
    # where the definitions end, whatever statement keeps it from replaying.
    refuse ? _rk_check_replay_program(closest...; prefix, exported=true,
        state_version=_rk_fitted_state_version(state)) : nothing
end

# Whether a plan calls `@brm` components: as submodels, or in a plate's cells.
_rk_calls_components(plan::_RKValuePlan) = !isempty(_rk_plan_kernels(plan)) ||
    any(a -> a isa _RKPreparedSubmodelAssignment, _brm_statements(plan.assignments))
_rk_calls_components(_plan) = false

# Before 0.2.363 a grouped HSGP's index embedded its ordered labels and its
# block embedded their count. Re-emit that spelling only for comparison with
# the entire saved program. Bind the given program (`emitted`), so subsequent
# binders, resampling and exports all use the in-graph level set. Returns the
# state to replay, or `nothing` when no spelling of `plan` is the stored
# program, and beside it the spelling the stored program came closest to.
#
# An earlier BRM wrote a scalar field a constant reads into the program as
# its value. The saved program is compared in that spelling (`spelled`) when it
# does not hold such a constant as this BRM writes it. The replay binds the
# scalar the state holds (`scalars`), so nothing else of the state changes.
function _rk_recognised_fitted_state(state, plan, emitted, documentation; prefix, roles=nothing)
    spelled(candidate) = _rk_constants_as_stored(state.program, candidate, plan)
    # The saved program read as `candidate` writes it, beside `candidate`'s own.
    # Printing a program costs as much as emitting it, so its text is printed
    # once and passed on.
    function compared(candidate)
        text = _rk_program_statements(candidate)
        _rk_stored_program(state.program, candidate, text),
            vcat(text, _rk_generated_statements(plan, candidate))
    end
    candidate = spelled(emitted)
    stored, current = compared(candidate)
    program = candidate === emitted ? current : _rk_replay_statements(emitted, plan)
    stored == current && return (state.program == program ? state :
        _rk_with_fitted_program(state, program)), (stored, current)
    # Through 0.3.14 BRM left out of a program what no observation reaches. The
    # stored program is then this one without some of its unfitted statements,
    # which add no coordinate and no density: the same fit.
    if roles !== nothing && _rk_program_less_unfitted(stored, current, candidate, plan,
            () -> roles(emitted, plan))
        return _rk_with_fitted_program(state, program), (stored, current)
    end
    closest = (stored, current)
    # An earlier law era wrote fewer blocks as their law and the others in their
    # sampling spelling (src/rk_law_overlay.jl); before 0.2.451 every block was
    # written that way (era 0). That program and this one's target are the same
    # model, coordinates and density, so it is emitted again in the stored
    # program's era. Every earlier spelling below is also non-centred
    # (`laws = nothing`). The state replays as this BRM's, its program
    # included, as the eras below convert theirs: a carry that continues on the
    # replay stores this BRM's program.
    era = _rk_program_law_era(state.program)
    if era < _rk_law_spelling()
        earlier = _rk_with_law_era(era) do
            _rk_emit_ast(plan; documentation)
        end
        candidate = spelled(earlier)
        legacy = compared(candidate)
        ==(legacy...) && return _rk_with_fitted_program(state, program), legacy
        # That era's program without its unfitted statements is the same fit
        # too, by the roles RKPPL finds in that era's program.
        if roles !== nothing && _rk_program_less_unfitted(legacy..., candidate, plan,
                () -> _rk_with_law_era(() -> roles(earlier, plan), era))
            return _rk_with_fitted_program(state, program), legacy
        end
        closest = _rk_closer_program(closest, legacy)
    end
    literals = Dict{Symbol,Any}()
    by_input = Dict{Symbol,Symbol}()
    for predictor in _rk_regression(plan).predictors, term in predictor.terms
        opts = term.options
        term.kind === :hsgp && haskey(opts, :group_fit_source) &&
            !haskey(opts, :collection_levels) || continue
        levels = get(state.fits, (:levels, opts.group_column), nothing)
        levels === nothing && continue
        literals[opts.group_index] = levels
        by_input[opts.group_fit_source] = opts.group_column
    end
    options = isempty(literals) ? (;) : (; literal_hsgp_levels=literals)
    # Before 0.2.359 a cell bound these helpers for undotted + and -.
    # Re-emit the very same calls, including operand order and arity.
    # A splatted call still binds its helper today, so try the intervening
    # HSGP spelling as well when the helper alone doesn't identify the era.
    if any(s -> startswith(s, "binding: _rk_kernel_stan_add") ||
            startswith(s, "binding: _rk_kernel_stan_sub"), stored)
        for spelling in (:plain, :broadcast)
            legacy = compared(spelled(task_local_storage(_RK_LEGACY_CELL_ARITHMETIC, spelling) do
                _rk_emit_ast(plan; documentation, laws=nothing, options...)
            end))
            ==(legacy...) && return _rk_restore_hsgp_levels(state, emitted, program, by_input;
                prefix), legacy
            closest = _rk_closer_program(closest, legacy)
        end
    end
    if !isempty(literals)
        legacy = compared(spelled(_rk_emit_ast(plan; documentation, laws=nothing, options...)))
        ==(legacy...) && return _rk_restore_hsgp_levels(state, emitted, program, by_input;
            prefix), legacy
        closest = _rk_closer_program(closest, legacy)
    end
    nothing, closest
end
# Whether the program a state stored (`stored`) is `current`, the program of
# `emitted`, without some of the statements RKPPL's roles call unfitted: every
# name such a statement writes is a generated quantity or a definition no
# likelihood term reads. Every stored line must be a line of `current`, in
# order. Beside unfitted statements, `current` may hold definitions, bindings
# and inputs that no stored line names, which only the statements left out
# read. An overlay line is never left out: it states how a block is sampled.
# `roles()` lowers the program, so it is asked only when the lines alone do
# not already rule the stored program out.
#
# Through 0.3.15 an `mi()` response whose completed column nothing read was
# stated as its observed rows under the response's own name (`y = …`,
# `y .~ law`). This program names those rows `y_obs` beside the completion
# `y ~ …`. Where the roles leave that completion out, the lines of `current`
# are compared with the observed rows under the name the stored program gave
# them.
#
# Through 0.3.45 a `@plate` cell also left out the statements only an omitted
# response reads. A stored `@plate` statement that is not one of `current` is
# read as the `@plate` of `current` it is without such statements
# (`_rk_plate_less_unfitted`).
#
# The unfitted predictors `current` states take numbers of the generated inputs
# they share with the fitted ones, so a stored statement may read its own input
# under another number (`_rk_stored_input_numbers`).
function _rk_program_less_unfitted(stored, current, emitted, plan, roles)
    # A cell that alone lost statements leaves as many lines.
    length(stored) <= length(current) || return false
    stored = _rk_stored_input_numbers(stored, current)
    completions = _rk_value_completions(plan)
    whole = issubset(stored, current)
    lines = Set{String}(current)
    plates = whole ? Pair{String,Any}[] : Pair{String,Any}[
        _rk_statement_text(statement) => statement for statement in emitted.main.args
        if !(statement isa LineNumberNode) && _rk_plate_body(statement) !== nothing]
    filter!(plate -> !(first(plate) in stored), plates)
    whole || !isempty(plates) || !isempty(completions) || return false
    found = roles()
    found === nothing && return false
    unfitted = _rk_unfitted_names(found)
    # The stored `@plate` statement each `@plate` of `current` stands for.
    cells = Dict{String,String}()
    for line in stored
        line in lines && continue
        for (text, statement) in plates
            haskey(cells, text) && continue
            _rk_plate_less_unfitted(line, statement, unfitted) || continue
            cells[text] = line
            break
        end
    end
    whole = issubset(stored, union(lines, values(cells)))
    left_out = Pair{Set{Symbol},String}[]
    for statement in emitted.main.args
        statement isa LineNumberNode && continue
        written = _rk_source_outputs!(Set{Symbol}(), statement)
        isempty(written) || !issubset(written, unfitted) ||
            push!(left_out, written => _rk_statement_text(statement))
    end
    unread = whole ? () : filter(c -> any(statement -> c.source in first(statement), left_out),
        collect(completions))
    whole || !isempty(unread) || return false
    rows = Pair{Regex,String}[Regex("\\b\\Q$(c.observed)\\E\\b") => string(c.source)
        for c in unread]
    stated(line) = foldl(replace, rows; init=line)
    skippable = Dict{String,Set{Symbol}}(
        stated(last(statement)) => first(statement) for statement in left_out)
    omitted = Set{Symbol}()
    # The stored program stated such a response's law on its observed rows by
    # the name this one binds for the completion: the same callable.
    laws = Set{String}("binding: " * string(first(binding)) for binding in emitted.bindings
        if any(c -> c.distribution.callable === last(binding), unread))
    next = 1
    for written_line in current
        cell = get(cells, written_line, nothing)
        line = stated(written_line)
        if next <= length(stored) && (stored[next] == line || stored[next] == cell)
            next += 1
        elseif startswith(line, "statement: ")
            haskey(skippable, line) || return false
            union!(omitted, skippable[line])
        elseif startswith(written_line, "component prior input: ")
            # Older files could omit a whole unfitted call. Never waive
            # a missing input of a call that the file did retain.
            any(name -> startswith(written_line, "component prior input: $name."), omitted) ||
                return false
            # A collection's flattened result can be unused even though
            # the plate that writes its cells still contributes to the fit.
            for kernel in _rk_plan_kernels(plan)
                startswith(written_line, "component prior input: $(kernel.name).") || continue
                kernel.cells in omitted || return false
            end
        elseif startswith(line, "overlay: ")
            return false
        elseif line in laws
            continue
        else
            name = _rk_program_line_name(line)
            name === nothing && return false
            word = Regex("\\b\\Q$name\\E\\b")
            any(kept -> occursin(word, kept), stored) && return false
        end
    end
    next > length(stored)
end

# The program `stored` with the generated inputs its statements read under the
# numbers `current` gives them.
#
# The planner numbers the inputs it generates for each predictor of a factor
# (`x_levels`, `x_levels_2`, `x_n`, `x_n_2`: `_rk_mint_generated!`), and an index
# several predictors share reads the last one's. A program stored without its
# unfitted predictors therefore numbers a fitted statement's inputs otherwise. A
# generated input is a constant the program holds beside its statements
# (`input: name = value`), so a statement that reads another input of the same
# value is the same statement. Each stored statement `current` lacks is replaced
# by the one of `current` it equals up to such inputs. The input lines are then
# those the statements read: an input no statement reads says nothing about the
# fit, and its number may name another value in `current`. Every other line, and
# a program no statement of which is replaced, stays as it is.
function _rk_stored_input_numbers(stored, current)
    fitted, replay = _rk_program_inputs(stored), _rk_program_inputs(current)
    (isempty(fitted) || isempty(replay)) && return stored
    unmatched(lines, others, inputs) = Pair{String,Any}[line => parsed
        for (line, parsed) in ((line, _rk_input_reader(line, inputs))
            for line in lines if !(line in others)) if parsed !== nothing]
    candidates = unmatched(current, Set{String}(stored), replay)
    isempty(candidates) && return stored
    renumbered = Dict{String,String}()
    for (line, parsed) in unmatched(stored, Set{String}(current), fitted)
        k = findfirst(c -> _rk_equal_up_to_inputs(parsed, last(c), fitted, replay), candidates)
        k === nothing || (renumbered[line] = first(candidates[k]))
    end
    isempty(renumbered) && return stored
    program, inputs = String[], Set{Tuple{Symbol,String}}()
    for line in stored
        startswith(line, "input: ") && continue
        written = get(renumbered, line, line)
        push!(program, written)
        values = written === line ? fitted : replay
        for name in _rk_line_names(written)
            haskey(values, name) && push!(inputs, (name, values[name]))
        end
    end
    # Where the input lines stood, in the order `_rk_generated_statements` gives.
    place = count(line -> !startswith(line, "input: "),
        @view stored[1:findfirst(startswith("input: "), stored)])
    splice!(program, place+1:place,
        String["input: $name = $value" for (name, value) in sort!(collect(inputs))])
    program
end

# The generated inputs of a program's lines, each with the text of its value.
function _rk_program_inputs(lines)
    inputs = Dict{Symbol,String}()
    for line in lines
        m = match(r"^input: (\S+) = (.*)$"s, line)
        m === nothing || (inputs[Symbol(m[1])] = m[2])
    end
    inputs
end

# The names a program line spells.
_rk_line_names(line) = Set{Symbol}(Symbol(m.match) for m in eachmatch(r"[\p{L}_][\w!]*", line))

# The parsed statement or overlay statement `line` is when it reads one of
# `inputs`, or `nothing`. A definition reads its arguments alone.
function _rk_input_reader(line, inputs)
    kind = startswith(line, "statement: ") ? "statement: " :
        startswith(line, "overlay: ") ? "overlay: " : return nothing
    any(name -> haskey(inputs, name), _rk_line_names(line)) || return nothing
    parsed = Meta.parse(chopprefix(line, kind); raise=false)
    _rk_ast_has_error(parsed) ? nothing : Expr(:tuple, kind, parsed)
end

# Whether the stored expression `a` is `b` of the current program, where a name
# in `fitted`, the stored inputs, may be any name of `replay`, the current ones,
# that holds the same value.
_rk_equal_up_to_inputs(a, b, _fitted, _replay) = typeof(a) === typeof(b) && isequal(a, b)
function _rk_equal_up_to_inputs(a::Symbol, b::Symbol, fitted, replay)
    haskey(fitted, a) || return a === b && !haskey(replay, b)
    fitted[a] == get(replay, b, nothing)
end
_rk_equal_up_to_inputs(a::Expr, b::Expr, fitted, replay) = a.head === b.head &&
    length(a.args) == length(b.args) &&
    all(_rk_equal_up_to_inputs(x, y, fitted, replay) for (x, y) in zip(a.args, b.args))

# Whether the stored program line `line` is the `@plate` `statement` without
# some of its cell statements, the others kept whole and in order. A statement
# left out writes only `unfitted` names (`_rk_source_outputs!`), or is a cell
# local (`q = …`) that no kept statement reads. Either adds no coordinate and
# no density.
function _rk_plate_less_unfitted(line, statement, unfitted)
    body = _rk_plate_body(statement)
    body === nothing && return false
    startswith(line, "statement: ") || return false
    parsed = Meta.parse(chopprefix(line, "statement: "); raise=false)
    _rk_ast_has_error(parsed) && return false
    stored = _rk_plate_body(parsed)
    stored === nothing && return false
    texts = String[_rk_program_text(cell) for cell in stored]
    kept = Any[]
    locals = Symbol[]
    for cell in body
        if length(kept) < length(texts) && _rk_program_text(cell) == texts[length(kept) + 1]
            push!(kept, cell)
            continue
        end
        cell = _brm_undoc(cell)
        if Meta.isexpr(cell, :(=), 2) && first(cell.args) isa Symbol
            push!(locals, first(cell.args))
            continue
        end
        written = _rk_source_outputs!(Set{Symbol}(), cell)
        !isempty(written) && issubset(written, unfitted) || return false
    end
    length(kept) == length(texts) || return false
    reads = _rk_source_symbols!(Set{Symbol}(), kept)
    any(in(reads), locals) && return false
    plate = _brm_undoc(statement)
    loop = last(plate.args)
    _rk_statement_text(Expr(:macrocall, plate.args[1:end-1]...,
        Expr(:for, first(loop.args), Expr(:block, kept...)))) == line
end

# The name a definition, binding or input line of a program gives.
function _rk_program_line_name(line::AbstractString)
    startswith(line, "binding: ") && return chopprefix(line, "binding: ")
    m = match(r"^(?:prior )?input: (\S+) = ", line)
    m === nothing || return m[1]
    startswith(line, "definition: ") || return nothing
    definition = Meta.parse(chopprefix(line, "definition: "); raise=false)
    _rk_ast_has_error(definition) && return nothing
    name = _rk_definition_name(definition)
    name === nothing ? nothing : string(name)
end
_rk_definition_name(_x) = nothing
function _rk_definition_name(x::Expr)
    if x.head in (:(=), :function) && Meta.isexpr(first(x.args), :call) &&
            first(first(x.args).args) isa Symbol
        return first(first(x.args).args)
    end
    x.head === :macrocall || return nothing
    for argument in Iterators.reverse(x.args)
        name = _rk_definition_name(argument)
        name === nothing || return name
    end
    nothing
end

# Whether `emitted` defines every name the fitted values `frozen` freeze: the
# program of the spelling the state was stored in does.
function _rk_defines_frozen(emitted, frozen)
    defined = Set{Symbol}()
    foreach(statement -> _rk_source_assignments!(defined, statement), emitted.main.args)
    all(in(defined), keys(frozen.values))
end

# Whether `state` holds every fitted value that a statement of `emitted` reads.
# One from a version that kept fewer of them does not.
function _rk_reads_only_held(emitted, plan, state)
    fitted = _rk_fitted_definitions(emitted, plan,
        Set{Symbol}(keys(_rk_plan_fit_inputs(plan))))
    held = keys(state.fitted.values)
    all(_rk_statement_reads(emitted, plan)) do (statement, reads)
        _rk_fitted_definition(statement, fitted) !== nothing ||
            all(name -> !haskey(fitted, name) || name in held, reads)
    end
end

# Of two (stored, replay) pairs, the one whose replay agrees longer with the
# stored program. With `shared`, at the same first difference, the one with fewer
# statements only one side has.
function _rk_closer_program(a, b; shared::Bool=false)
    ka, kb = _rk_first_program_difference(a...), _rk_first_program_difference(b...)
    shared && ka == kb &&
        return _rk_unshared_statements(b...) < _rk_unshared_statements(a...) ? b : a
    kb > ka ? b : a
end

# How many statements one program has and the other lacks, repeats counted.
function _rk_unshared_statements(fitted, replay)
    counts = Dict{String,Int}()
    foreach(line -> counts[line] = get(counts, line, 0) + 1, fitted)
    foreach(line -> counts[line] = get(counts, line, 0) - 1, replay)
    sum(abs, values(counts); init=0)
end

# `state` with `program` as the program it stores, every other field as it is.
_rk_with_fitted_program(state::BRMFittedState, program) = BRMFittedState(
    (name === :program ? program : getfield(state, name) for name in fieldnames(BRMFittedState))...)

function _rk_restore_hsgp_levels(state, emitted, program, by_input; prefix)
    values, inputs = state.fitted.values, state.fitted.inputs
    reads, twins = copy(state.fitted_reads), copy(state.fit_twins)
    for statement in emitted.main.args
        s = _brm_undoc(statement)
        Meta.isexpr(s, :(=), 2) || continue
        name, rhs = s.args
        Meta.isexpr(rhs, :call, 2) && rhs.args[1] === :brm_fit_levels || continue
        input = rhs.args[2]
        haskey(by_input, input) || continue
        column = by_input[input]
        levels = state.fits[(:levels, column)]
        # A grouping also used by a random effect may already be frozen.
        if haskey(values, name)
            isequal(values[name], levels) || _brm_replay_error(:version_mismatch,
                "The saved fit holds conflicting fitted levels for `$column` and cannot be restored.",
                "$prefix: the fitted state holds conflicting levels for `$column`";
                state_version=_rk_fitted_state_version(state))
            continue
        end
        # For a new input, the saved label vector alone suffices to compute
        # this level set. Its absent input needs no training-row count.
        values = merge(values, (; name => levels))
        haskey(inputs, input) || (inputs = merge(inputs, (; input =>
            (type=Vector{state.columns[column]}, size=size(levels)))))
        reads[name] = [input]
        twins[input] = column
    end
    frozen = typeof(state.fitted)(values, inputs)
    BRMFittedState(state.format, frozen, sort!(collect(keys(twins))), reads, twins,
        state.fits, state.constants, state.scalars, state.declaration, program,
        state.coordinates, state.columns, state.responses, state.held_out)
end

# A builder declares a scalar a `@plate` cell reads only when its data holds it,
# so a model built on a design that omitted one has no data field to rebind, on
# this replay or on a later one of its backend.
Base.@nospecializeinfer function _rk_declare_scalars(@nospecialize(brmi::BRMI), scalars)
    operations = brmi.operations
    undeclared = Symbol[]
    for name in keys(scalars)
        _brm_has_operation(brmi, name) || push!(undeclared, name)
    end
    names = Tuple(sort!(undeclared))
    isempty(names) && return brmi
    BRMI(merge(NamedTuple{names}(map(name -> NamedColumn(name, DataColumn(scalars[name])), names)),
        operations), brmi.documentation)
end

# A data-free open, its replays and their helpers run once per design. None
# specializes on the model, whose type spells its columns, so a process
# compiles them once for every model (snag `brm-methods-spec-39436695`).
"""
    RKBRMI(brmi::BRMI, state::BRMFittedState; resample_groups=())

Rebuild the fitted RK backend on the data in `brmi` (`builder(design)`).
The frozen preprocessing in `state` ([`brm_fitted_state`](@ref)) can include
a whole training vector or matrix used as a prior argument. The caller
need not supply the original training table.

The backend keeps the fit's program and coordinates. Its bound
inputs and graph values equal those of `reprocess(rk, design; resample_groups)`
on the training fit `rk`. Replay binds the frozen values computed
from the fit-role inputs (`x_fit`).
[`reprocess`](@ref) and [`rk_design_binder`](@ref) on the result replay further
designs from `state` as well. `brmi` must be the fit's model (the same
declaration); a design `reprocess` refuses is refused with the same error.
There is one exception: with `resample_groups`, an `mi(x)` covariate may be missing in
other rows than in the fit. The result is then a model of `brmi`'s own rows, such
as a window of new units for `brm_svi_fit`, whose missing entries are its own
coordinates, and a draw of the fit does not apply to it.
If an older state marked a response with `held_out`, omit that column on
every replay. Re-exporting the state preserves the mark.
"""
Base.@nospecializeinfer function RKBRMI(@nospecialize(brmi::BRMI), state::BRMFittedState;
        @nospecialize(resample_groups=()), kwargs...)
    _rk_check_keywords(kwargs)
    _rk_fitted_replay(brmi, _rk_brmi_data(brmi, state), state; resample_groups)
end

# An optional prior stays if the fit has its address, also where the model's rows
# lack the level it names.
Base.@nospecializeinfer _rk_fitted_optional_priors(@nospecialize(brmi::BRMI), state,
        training=state.scalars, groups=Set{Symbol}()) =
    _rk_on_fitted_levels(_brm_resolve_optional_priors, brmi, state, training, groups)

# `f(brmi)` with the fit's levels in place of those of a replay's rows.
Base.@nospecializeinfer _rk_on_fitted_levels(f, @nospecialize(brmi::BRMI), ::Nothing) = f(brmi)
Base.@nospecializeinfer _rk_on_fitted_levels(f, @nospecialize(brmi::BRMI), state::BRMFittedState,
        training=state.scalars, groups=Set{Symbol}()) =
    _brm_with_frozen_replay(f, _BRMFrozenReplay(training, groups, state.fits, nothing), brmi)

# The data columns of a model, as the replay data they rebind to under `state`.
Base.@nospecializeinfer function _rk_brmi_data(@nospecialize(brmi::BRMI), state=nothing)
    # Data preparation resolves prior addresses too. Match the training
    # constructor before it sees optional addresses for absent model terms.
    brmi = state === nothing ? _brm_resolve_optional_priors(brmi) :
        _rk_fitted_optional_priors(brmi, state)
    columns = _brm_backend_context(brmi; retain_mm_sources=true).data
    # Reconstruction needs the original payloads, before backend preparation
    # turns collection axes and observed-member rows into numeric arrays.
    # Keep prepared fields as a fallback, but let raw data take precedence.
    for op in _brm_operation_values(brmi)
        _rk_raw_data_columns!(columns, op)
    end
    names = Tuple(sort!(collect(keys(columns))))
    NamedTuple{names}(Tuple(columns[name] for name in names))
end

# What a data-free backend binds from its fitted state: the frozen values of the
# fit, less those a resampled grouping refits from the replay's own data
# (`frozen`, RKPPL's record), for the groupings it resamples.
struct _RKFittedReplay
    state::BRMFittedState
    frozen::Any
    resample::Tuple{Vararg{Symbol}}
end
Base.@nospecializeinfer _rk_fitted_state(@nospecialize(rk::RKBRMI)) =
    rk.fitted === nothing ? nothing : rk.fitted.state

# The model a backend retains, its prior addresses resolved. A data-free replay
# holds its own rows, and they can lack a level an address names: the fit's
# levels say what the address reaches.
Base.@nospecializeinfer _rk_resolved_parent(@nospecialize(parent), @nospecialize(fitted),
        @nospecialize(rows)) = _brm_resolve_prior_addresses(parent)
Base.@nospecializeinfer _rk_resolved_parent(@nospecialize(parent), fitted::_RKFittedReplay,
        rows::_RKReplayRows) =
    _brm_with_frozen_replay(_brm_resolve_prior_addresses, rows.frozen, parent)

# `f(parent(rk))`, for a reader of the model's coefficient names.
_rk_on_named_parent(f, @nospecialize(rk::RKBRMI)) =
    rk.fitted === nothing || rk.replay_rows === nothing ? f(parent(rk)) :
        _brm_with_frozen_replay(f, rk.replay_rows.frozen, parent(rk))

# The fit-role inputs a resampled grouping's values are refitted from.
_rk_resampled_fit_inputs(state::BRMFittedState, groups) =
    Set{Symbol}(input for (input, column) in state.fit_twins if column in groups)

# A partially redrawn joint table still reads the fitted labels of its kept
# columns. Store labels, never training rows, and use them as the fit-role
# inputs when recomputing that table from a data-free fit.
Base.@nospecializeinfer function _rk_kept_joint_groups(@nospecialize(template), state, groups)
    values = Dict{Symbol,Any}()
    isempty(groups) && return values
    for (key, bucket) in _sb_collect_id_buckets(template)
        _sb_bucket_joins_columns(bucket) || continue
        columns = name.(_sb_bucket_group_columns(bucket))
        any(in(groups), columns) || continue
        for column in columns
            column in groups && continue
            haskey(state.fits, (:levels, column)) || _brm_replay_error(:version_mismatch,
                "The saved fit lacks the fitted labels of `$column` needed for partial resampling and must be exported again.",
                "RK data-free replay: partial resampling of joined block `|$(first(key))|` " *
                "needs the fitted labels of `$column`; export the fitted state again from the training fit";
                state_version=_rk_fitted_state_version(state))
            values[column] = state.fits[(:levels, column)]
        end
    end
    values
end

# A `constant(...)` input is a field of the data, or else a value of the
# builder's scope (`_brm_constant_input`). A design may omit a field the fit
# read, and the scope may bind that name too: Base's `time`, Distributions'
# `scale`, a number in the model's module. The builder then took the scope's
# value. The state names the fit's data fields, so such an input is that field,
# omitted from the design, and replay restores it as it does any other.
struct _RKFittedConstantFields <: _BRMRebindPass
    fields::Set{Symbol}
    rebuilt::_BRMRebuiltDeclarations
end
_rk_scope_over_field(node::ExprColumn{typeof(constant)}, fields) =
    any(((key, input),) -> input isa _BRMConstantScopeValue && key in fields,
        zip(first(getargs(node)).inputs, Base.tail(getargs(node))))
function _brm_rebind_value(x::NamedColumn, pass::_RKFittedConstantFields)
    parent(x) isa Union{DataColumn,MissingColumn} && return x
    _brm_rebuild_declaration(x, pass, pass.rebuilt)
end
function _brm_rebind_value(x::ExprColumn{typeof(constant)}, pass::_RKFittedConstantFields)
    _rk_scope_over_field(x, pass.fields) || return x
    spec = first(getargs(x))
    inputs = map(spec.inputs, Base.tail(getargs(x))) do key, input
        input isa _BRMConstantScopeValue && key in pass.fields ?
            NamedColumn(key, MissingColumn()) : input
    end
    _brm_constant_with(ExprColumn(constant, spec, inputs...), nothing)
end
Base.@nospecializeinfer function _rk_fitted_constant_fields(@nospecialize(template::BRMI), state)
    fields = union!(Set{Symbol}(keys(state.columns)), keys(state.scalars))
    any(_brm_operation_values(template)) do op
        op isa NamedColumn && _brm_is_constant_declaration(parent(op)) &&
            _rk_scope_over_field(last(getargs(parent(op), 2)), fields)
    end || return template
    _brm_rebind_brmi(template, _RKFittedConstantFields(fields, _BRMRebuiltDeclarations()))
end

# A data-free replay of `new_data`: planned from `state` alone
# (`_rk_fitted_replay_plan`), bound with the fitted values frozen in place of the
# fit-role inputs, on the graph of `previous` (a data-free backend this replays)
# when its program's callables are the same.
Base.@nospecializeinfer _rk_fitted_replay(@nospecialize(template::BRMI),
        @nospecialize(new_data), state::BRMFittedState; @nospecialize(resample_groups=()),
        @nospecialize(previous=nothing),
        prefix="RK data-free replay", coordinates=:fixed) =
    _rk_fitted_replay_of(template, new_data, state, resample_groups, previous,
        prefix, coordinates)
# Positional, so a replay of a data-free backend passes it without a keyword
# tuple whose type spells the backend's model (snag `brm-methods-spec-39436695`).
Base.@nospecializeinfer function _rk_fitted_replay_of(@nospecialize(template::BRMI),
        @nospecialize(new_data), state::BRMFittedState, @nospecialize(resample_groups),
        @nospecialize(previous::Union{Nothing,RKBRMI}), prefix, coordinates)
    coordinates in (:fixed, :growing, :bridged) || throw(ArgumentError(
        "$prefix: unsupported coordinate replay mode $coordinates"))
    coordinates === :growing && !isempty(resample_groups) && throw(ArgumentError(
        "$prefix: growing windows retain the fitted group levels"))
    template = _rk_fitted_constant_fields(template, state)
    # A replay of a data-free backend keeps the roles that backend was stated in.
    plan, emitted, state, replay_rows = _rk_fitted_replay_plan(template, new_data, state;
        resample_groups, prefix,
        inactive=previous === nothing ? nothing : _rk_regression(previous.plan).inactive)
    groups = replay_rows.frozen.resample
    # A state opened with resampled groups is a model of its own rows: a window of
    # new units, or a slice of the units. Its missing entries are its own, as its
    # levels are, and no draw of the fit applies to it.
    # Else they are those of the model whose draws the replay reads.
    record = previous === nothing ? state.fits : _rk_recorded_missing_rows(previous)
    fit_rows = Dict{Symbol,Any}(source => rows
        for ((tag, source), rows) in record if tag === :missing_rows)
    previous === nothing && !isempty(groups) || coordinates === :bridged ||
        _rk_check_completion_rows(plan, fit_rows, (), state.coordinates; prefix,
            growing=coordinates === :growing)
    groups = Tuple(sort!(collect(groups)))
    frozen = _rk_frozen_subset(state, _rk_resampled_fit_inputs(state, groups))
    keep = _rk_kept_sites(state)
    program, bound, model = _rk_fitted_build(emitted, plan, frozen, previous;
        declaration=state.declaration, keep)
    model_plan = previous !== nothing && model === previous.model ? previous.model_plan : plan
    # As in `_rk_frozen_reprocess`: a compatible replay reads the fit's batches.
    compatible = previous !== nothing && isempty(groups) &&
        (coordinates !== :bridged || _rk_completion_rows(plan) == fit_rows)
    generated_design = if compatible
        fit = previous.generated_design === nothing ? previous : previous.generated_design.fit
        (; fit, data=_brm_sealed_data(new_data))
    end
    backend = RKBRMI(template, plan, model;
        program, bound, source=template, fitted=_RKFittedReplay(state, frozen, groups), model_plan,
        replay_rows, keep, generated_design,
        draw_binding=compatible ? previous.prepared.draw_binding : Ref(nothing))
    if isempty(groups)
        names = _rk_layout_coordinate_names(backend)
        if coordinates === :growing
            issubset(Set(state.coordinates), Set(names)) || _brm_replay_error(:data_mismatch,
                "The new data removes fitted coordinates from a growing window.",
                "$prefix: a growing window cannot remove fitted coordinates";
                state_version=_rk_fitted_state_version(state))
        else
            names == state.coordinates || _rk_fitted_coordinates_error(prefix,
                state.coordinates, names; state_version=_rk_fitted_state_version(state))
        end
    end
    backend
end

function _rk_fitted_coordinates_error(prefix, fitted, names;
        state_version::Union{Nothing,VersionNumber}=nothing)
    message = _rk_fitted_coordinates_message(prefix, fitted, names)
    if length(fitted) == length(names) && Set(fitted) == Set(names)
        k = findfirst(i -> fitted[i] !== names[i], eachindex(fitted))
        fitted_coord = k === nothing ? nothing : string(fitted[k])
        replay_coord = k === nothing ? nothing : string(names[k])
        detail = k === nothing ? "" :
            "same $(length(fitted)) coordinates in another order; first differing position $k: fitted=$fitted_coord, replay=$replay_coord"
        _brm_replay_error(:version_mismatch,
            "The fitted state holds this model's coordinates in an older statement order and must be exported again.",
            message; fitted=fitted_coord, replay=replay_coord, detail, state_version)
    end
    _brm_replay_error(:data_mismatch,
        "The new data changes the fitted coordinates, so the fit's draws do not apply to it.",
        message;
        detail="$(length(fitted)) fitted coordinates, $(length(names)) on the replay",
        state_version)
end

# Why a fitted state's coordinates are not the replay's. The same coordinates
# in another order are a state stored by a BRM that ordered the statements
# differently (through 0.3.14 a block could stand above a sampled scalar it
# reads); the stored draws then apply once their rows are reordered by name.
function _rk_fitted_coordinates_message(prefix, fitted, names)
    if length(fitted) == length(names) && Set(fitted) == Set(names)
        order = Int[something(i) for i in indexin(names, fitted)]
        shown = length(order) <= 40 ? " (here `order = $(order)`)" : ""
        return "$prefix: the state holds this model's coordinates in another order. " *
            "The BayesianRegressionModels version that stored it ordered the model's " *
            "statements differently, and the coordinates follow the statements; the " *
            "coordinates themselves and the density are the same. Reorder the rows of " *
            "the stored draws by coordinate name, `U[order, :]` with `order = " *
            "indexin(names, state.coordinates)` for this version's `names`$shown, and " *
            "store the state again from a fit with this version (`brm_fitted_state`)."
    end
    "$prefix: the new data changes the fitted coordinates " *
        "($(length(fitted)) fitted, $(length(names)) on the " *
        "replay), so the fit's draws do not apply to it. A grouping whose " *
        "levels the replay does not freeze must be named in " *
        "`resample_groups`."
end

# The state `fitted` holds, for the same preprocessing under other declarations:
# `program` and `coordinates` of a program that states the blocks otherwise, or
# holds the generated parameters `keep` as coordinates.
function _rk_restated(state::BRMFittedState; program=state.program, coordinates, keep=())
    fits = isempty(keep) ? state.fits :
        merge(state.fits, Dict{Tuple{Symbol,Symbol},Any}(
            _BRM_FITTED_STATE_KEPT_KEY => collect(Symbol, keep)))
    changed = (; program, coordinates, fits)
    BRMFittedState((get(changed, name, getfield(state, name))
        for name in fieldnames(BRMFittedState))...)
end

# A data-free backend with its blocks stated whole (`_rk_joined_backend`), opened
# from the state such a fit would have exported.
Base.@nospecializeinfer function _rk_joined_fitted(@nospecialize(rk::RKBRMI))
    (; state, resample) = rk.fitted
    rows = rk.replay_rows
    template = rows === nothing ? brm_source(rk) : rows.brmi
    data = _rk_brmi_data(template, state)
    plan, emitted, state, _ = _rk_fitted_replay_plan(template, data, state;
        resample_groups=resample, prefix="rk_generated_replay", joined=true)
    frozen = _rk_frozen_subset(state, _rk_resampled_fit_inputs(state, resample))
    joined = _rk_restated(state; program=_rk_replay_statements(emitted, plan),
        coordinates=_rk_emitted_coordinates(emitted, plan, frozen))
    _rk_fitted_replay_of(template, data, joined, resample, nothing,
        "rk_generated_replay", :fixed)
end

# The frozen values of a fitted backend's named definitions, the translated
# program and binding of a data-free plan, and its graph (ReactiveKernels
# package extension).
function _rk_frozen_values end
function _rk_fitted_build end
function _rk_frozen_subset end
# The role RKPPL's activity analysis gives each authored name of an emitted
# program bound as `plan` binds it (ReactiveKernels package extension).
function _rk_emitted_roles end
# The coordinates of that program (ReactiveKernels package extension).
function _rk_emitted_coordinates end

function Base.show(io::IO, state::BRMFittedState)
    nfits = count(key -> first(key) !== :brm_version, keys(state.fits))
    print(io, "BRMFittedState(", length(state.fitted.values), " fitted value",
        length(state.fitted.values) == 1 ? "" : "s", ", ", nfits, " planner fit",
        nfits == 1 ? "" : "s", ", ", length(state.constants), " constant",
        length(state.constants) == 1 ? "" : "s", ", ", length(state.coordinates),
        " coordinates)")
end
function Base.show(io::IO, ::MIME"text/plain", state::BRMFittedState)
    show(io, state)
    for (name, value) in pairs(state.fitted.values)
        print(io, "\n  ", name, " = ", value isa AbstractArray ?
            string(summary(value)) : repr(value))
    end
end
