# src/rk_centering_cells.jl — an RKBRMI's adaptive-centring cells as the
# `cells` of ReactiveKernelsPPL's `jax_source(built, plan; cells)` (decision
# `BayesianRegressionModels/decisions/2026-12-01T10-05-24-275-14cvta4`, todo
# `BayesianRegressionModels:jax-cells/todos/2026-12-01T10-06-02-214-0f1zn0u`).
#
# `adaptive_centering_cells` states each cell's location and log scale as plain
# data indexed by unconstrained coordinates. RKPPL's charted module takes a cell
# as one whole identity-transformed latent whose location and log scale are
# named values of the program. `rk_centering_cells` appends those values to the
# program as definitions that read the program's own coefficients, scales and
# data (`rkppl_in_graph`): a random-effect cell's location reads the population
# coefficients through least-squares weights that data-only definitions compute
# from the program's level index, random-effect design columns and population
# design, or directly for a model-valued slope with no such projection.
# Its log scale reads the block's scales (sampled, bounded, known or
# R2D2-derived), its correlation factor's diagonal and its Student-t mixing
# weights; an HSGP cell's log scale reads the spectral
# scale the program multiplies the weights by. Sizes stay inputs of those
# definitions (`runtime-model-dimensions`). `rk` and its program are never
# modified: the definitions go into a copy merged with RKPPL's `Base.merge`.

# ---- In-graph helpers ----------------------------------------------------------
#
# `@_brm_source` (src/traceable_definitions.jl): Julia runs these methods, and
# `jax_source` and `cpp_source` translate the same bodies, the data-only ones
# into the module's `prepare_data` and the entry's host code. Their names are
# imported into the shared source scope (`_RK_SOURCE_IMPORTS`).

# Per grouping level `g`, the least-squares weight of each column of `X` on the
# level's one-column random-effect design `design` (all ones for an intercept):
# `W[g, j] = Σ design[i] * X[i, j] / Σ design[i]^2` over the rows `i` with
# `level[i] == g`. That is the weight `(Z_g \ X[I_g, j])` of adaptive centring's
# projected location (src/adaptive_centering_projection.jl) for a grouping with
# one design column; a column equal to the design has weight exactly 1. A level
# whose design is zero on all its rows, or that has no rows, has weight 0.
@_brm_source function brm_level_projection(level::AbstractVector, design::AbstractVector,
                                           X::AbstractMatrix, n_levels::Integer)
    P = size(X, 2)
    numerator = zeros(n_levels, P)
    denominator = zeros(n_levels)
    for i in 1:length(level)
        g = level[i]
        denominator[g] = denominator[g] + design[i] * design[i]
        for j in 1:P
            numerator[g, j] = numerator[g, j] + design[i] * X[i, j]
        end
    end
    weights = zeros(n_levels, P)
    for g in 1:n_levels
        if denominator[g] > 0
            for j in 1:P
                weights[g, j] = numerator[g, j] / denominator[g]
            end
        end
    end
    weights
end

# Each row's slot among the distinct `codes` of its level, in order of first
# appearance: the column of the padded per-level tables below.
@_brm_source function _brm_level_code_slots(level::AbstractVector, codes::AbstractVector,
                                              n_levels::Integer)
    width = 0
    for i in 1:length(codes)
        if codes[i] > width
            width = codes[i]
        end
    end
    seen = Dict{Int,Int}()
    counts = zeros(Int, n_levels)
    slots = zeros(Int, length(level))
    for i in 1:length(level)
        key = (level[i] - 1) * width + codes[i]
        slot = get(seen, key, 0)
        if slot == 0
            counts[level[i]] = counts[level[i]] + 1
            slot = counts[level[i]]
            seen[key] = slot
        end
        slots[i] = slot
    end
    slots
end

# The widest level's number of distinct codes.
@_brm_source function _brm_level_code_width(slots::AbstractVector)
    width = 0
    for i in 1:length(slots)
        if slots[i] > width
            width = slots[i]
        end
    end
    width
end

# A factor's codes per level: `index[g, m]` is the `m`-th distinct code among
# level `g`'s rows, a level with fewer codes padded with code 1 (at weight 0 in
# `brm_level_share_weights`). Its width is the largest number of distinct codes
# in one level, so the table holds at most one entry per row.
@_brm_source function brm_level_share_index(level::AbstractVector, codes::AbstractVector,
                                            n_levels::Integer)
    slots = _brm_level_code_slots(level, codes, n_levels)
    index = ones(Int, n_levels, _brm_level_code_width(slots))
    for i in 1:length(level)
        index[level[i], slots[i]] = codes[i]
    end
    index
end

# The least-squares weight of each code's indicator column on level `g`'s
# one-column design `design`, in `brm_level_share_index`'s layout:
# `Σ design[i] / Σ design[j]^2` over the level's rows `i` holding the code and
# all its rows `j` (a level's share of the code under an intercept design).
@_brm_source function brm_level_share_weights(level::AbstractVector, design::AbstractVector,
                                              codes::AbstractVector, n_levels::Integer)
    slots = _brm_level_code_slots(level, codes, n_levels)
    weights = zeros(n_levels, _brm_level_code_width(slots))
    denominator = zeros(n_levels)
    for i in 1:length(level)
        g = level[i]
        denominator[g] = denominator[g] + design[i] * design[i]
        weights[g, slots[i]] = weights[g, slots[i]] + design[i]
    end
    for g in 1:n_levels
        for m in 1:size(weights, 2)
            if denominator[g] > 0
                weights[g, m] = weights[g, m] / denominator[g]
            else
                weights[g, m] = 0.0
            end
        end
    end
    weights
end

# Per grouping level `g`, the least-squares weight on design column `m` of each
# column of `X`, on the level's random-effect design `Z` (one column per
# random-effect term of the grouping on the predictor: all ones for an
# intercept): `W[g, j] = (Z_g \ X[I_g, j])[m]` over the rows `I_g` with
# `level[i] == g`. That is adaptive centring's projected location
# (src/adaptive_centering_projection.jl) for a grouping with several design
# columns, `(1 + x | g)` or `(1 + x || g)`. As `_adaptive_kept_columns` does,
# modified Gram-Schmidt on the level's rows drops a column within `1e-10`
# (relative) of the span of the kept ones before it; a dropped column `m`, or a
# level without rows, has weight 0.
@_brm_source function brm_level_joint_projection(level::AbstractVector, Z::AbstractMatrix,
                                                 m::Integer, X::AbstractMatrix,
                                                 n_levels::Integer)
    n = length(level)
    M = size(Z, 2)
    P = size(X, 2)
    # The rows of level `g` are `rows[start[g]:(start[g + 1] - 1)]`.
    counts = zeros(Int, n_levels)
    for i in 1:n
        counts[level[i]] = counts[level[i]] + 1
    end
    start = ones(Int, n_levels + 1)
    for g in 1:n_levels
        start[g + 1] = start[g] + counts[g]
    end
    filled = zeros(Int, n_levels)
    rows = zeros(Int, n)
    for i in 1:n
        g = level[i]
        rows[start[g] + filled[g]] = i
        filled[g] = filled[g] + 1
    end
    weights = zeros(n_levels, P)
    Q = zeros(n, M + 1)
    R = zeros(M + 1, M + 1)
    kept = zeros(Int, M)
    beta = zeros(M)
    y = zeros(M)
    for g in 1:n_levels
        lo = start[g]
        hi = start[g + 1] - 1
        nkept = 0
        for c in 1:M
            # Column `c`'s residual on the kept columns, in slot `nkept + 1`.
            norm2 = 0.0
            for a in lo:hi
                Q[a, nkept + 1] = Z[rows[a], c]
                norm2 = norm2 + Z[rows[a], c] * Z[rows[a], c]
            end
            for s in 1:nkept
                d = 0.0
                for a in lo:hi
                    d = d + Q[a, s] * Q[a, nkept + 1]
                end
                R[s, nkept + 1] = d
                for a in lo:hi
                    Q[a, nkept + 1] = Q[a, nkept + 1] - d * Q[a, s]
                end
            end
            residual2 = 0.0
            for a in lo:hi
                residual2 = residual2 + Q[a, nkept + 1] * Q[a, nkept + 1]
            end
            residual = sqrt(residual2)
            if residual > 1e-10 * max(1.0, sqrt(norm2))
                nkept = nkept + 1
                kept[nkept] = c
                R[nkept, nkept] = residual
                for a in lo:hi
                    Q[a, nkept] = Q[a, nkept] / residual
                end
            end
        end
        slot = 0
        for s in 1:nkept
            if kept[s] == m
                slot = s
            end
        end
        if slot > 0
            for j in 1:P
                for s in 1:nkept
                    d = 0.0
                    for a in lo:hi
                        d = d + Q[a, s] * X[rows[a], j]
                    end
                    y[s] = d
                end
                # Back substitution `R beta = Q' x`.
                for r in 1:nkept
                    s = nkept - r + 1
                    acc = y[s]
                    for t in (s + 1):nkept
                        acc = acc - R[s, t] * beta[t]
                    end
                    beta[s] = acc / R[s, s]
                end
                weights[g, j] = beta[slot]
            end
        end
    end
    weights
end

# `brm_level_joint_projection`'s weights of each code's indicator column, in
# `brm_level_share_index`'s layout: `W[g, s]` is the weight on design column `m`
# of the indicator of level `g`'s `s`-th distinct code.
@_brm_source function brm_level_joint_share_weights(level::AbstractVector, Z::AbstractMatrix,
                                                    m::Integer, codes::AbstractVector,
                                                    n_levels::Integer)
    slots = _brm_level_code_slots(level, codes, n_levels)
    indicators = zeros(length(level), _brm_level_code_width(slots))
    for i in 1:length(level)
        indicators[i, slots[i]] = 1.0
    end
    brm_level_joint_projection(level, Z, m, indicators, n_levels)
end

# `weights` with every level's weight of column `j` set to `value`. Adaptive
# centring does not project a population coefficient its grouping's design holds
# a column for: the term of that column reads it at weight 1 on every level,
# those the level's rows cannot identify it on included, and the grouping's
# other terms never do.
@_brm_source function brm_fixed_weight(weights::AbstractMatrix, j::Integer, value::Real)
    fixed = zeros(size(weights, 1), size(weights, 2))
    for g in 1:size(weights, 1)
        for c in 1:size(weights, 2)
            if c == j
                fixed[g, c] = value
            else
                fixed[g, c] = weights[g, c]
            end
        end
    end
    fixed
end

# The indicator columns of codes `offset + 1` to `offset + n_codes`, one row per
# entry of `codes`: the design of a factor whose `n_codes` coefficients follow
# `offset` reference codes.
@_brm_source function brm_code_indicators(codes::AbstractVector, offset::Integer,
                                          n_codes::Integer)
    indicators = zeros(length(codes), n_codes)
    for i in 1:length(codes)
        if codes[i] > offset
            indicators[i, codes[i] - offset] = 1.0
        end
    end
    indicators
end

# An HSGP weight's log scale from the spectral scale `scale` the program
# multiplies it by: `log s` above `exp(-110)`, and adaptive centring's smooth
# floor at `exp(-150)` below (`_adaptive_hsgp_floor`, whose bounds
# `_ADAPTIVE_HSGP_LOG_SCALE_EXACT` and `_FLOOR` these literals are; the
# `adaptive_centering_cells` docstring states the map). A long length scale
# underflows a high frequency's scale to 0; it reads as the smallest normal
# Float64, whose log already lies on the floor, so the value and its gradient
# stay finite where the exact log would be `-Inf`.
#
# A scalar function: the program broadcasts it over a term's spectral scales
# (`_rk_centering_hsgp_log_scales`), which ReactiveKernels writes into a buffer it
# reuses. A function of the whole vector is opaque to it and allocates its
# result and every intermediate on each evaluation.
@_brm_source function brm_centering_log_scale(scale::Real)
    value = log(max(scale, 2.2250738585072014e-308))
    shifted = value + 150.0
    ifelse(value > -110.0, value,
        -150.0 + (max(shifted, 0.0) + log1p(exp(-abs(shifted)))))
end
_rk_centering_hsgp_log_scales(spectral) =
    Expr(:., :brm_centering_log_scale, Expr(:tuple, spectral))

# ---- Reading the emitted program --------------------------------------------

# A dotted program name (`b_g.tau`) as the path expression a statement reads it by.
function _rk_centering_path(name)
    parts = Symbol.(split(String(name), '.'))
    foldl((a, b) -> Expr(:., a, QuoteNode(b)), parts[2:end]; init=parts[1])
end

# The summands of a sum `a .+ b .+ c` (nested or flat `.+` / `+`), else `[ex]`.
_rk_centering_summands(ex) = Meta.isexpr(ex, :call) && ex.args[1] in (:.+, :+) ?
    reduce(vcat, (_rk_centering_summands(a) for a in ex.args[2:end]); init=Any[]) : Any[ex]

# What `rk_centering_cells` reads of a backend, once per call.
struct _RKCenteringContext
    rk::RKBRMI
    names::Vector{String}
    # Main-block statements without docstrings: assignments by left-hand side,
    # and submodel calls `lhs ~ callee(args...)` by `lhs`.
    assignments::Dict{Symbol,Any}
    calls::Dict{Symbol,Expr}
    statements::Vector{Any}
    # Layout entries by name: `(; transform, offset, size)` (offset 1-based).
    entries::Dict{Symbol,NamedTuple}
    records::Vector{Any}
    walks::Dict{Symbol,NamedTuple}
    taken::Set{Symbol}
end

function _rk_centering_context(rk::RKBRMI, names)
    emitted = _rk_retained_program(rk)
    statements = Any[_brm_undoc(s) for s in emitted.main.args if !(s isa LineNumberNode)]
    assignments = Dict{Symbol,Any}()
    calls = Dict{Symbol,Expr}()
    for s in statements
        Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && (assignments[s.args[1]] = s.args[2])
        Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] isa Symbol &&
            Meta.isexpr(s.args[3], :call) && (calls[s.args[2]] = s.args[3])
    end
    taken = _rk_source_symbols!(Set{Symbol}(), emitted.main.args)
    union!(taken, keys(rk.plan.columns))
    records = _rk_coordinate_records(rk; adaptive=true)
    walks = Dict{Symbol,NamedTuple}(r.declaration => r for r in records if r.kind === :rw)
    _RKCenteringContext(rk, names, assignments, calls, statements,
        _rk_centering_entries(rk.model), records, walks, taken)
end

# A fresh program name from `base`, reserved in the context.
function _rk_centering_name!(cx::_RKCenteringContext, base)
    name = Symbol(base)
    k = 1
    while name in cx.taken
        k += 1
        name = Symbol(base, "_", k)
    end
    push!(cx.taken, name)
    name
end

# The layout entry holding coordinate `i`, and `i`'s value as a program
# expression: the entry itself for a scalar, else its linear element.
function _rk_centering_coordinate(cx::_RKCenteringContext, i::Int)
    for (name, e) in cx.entries
        e.offset <= i < e.offset + e.size || continue
        expr = cx.names[i] == String(name) ? _rk_centering_path(name) :
            Expr(:ref, _rk_centering_path(name), i - e.offset + 1)
        return (; entry=name, expr, e.transform)
    end
    nothing
end

# Whether the cells' compiled values `effects` are, in order, every coordinate
# of one identity-transformed layout entry `latent`.
function _rk_centering_whole(cx::_RKCenteringContext, latent::Symbol, effects)
    e = get(cx.entries, latent, nothing)
    e !== nothing && e.transform === :identity && e.size == length(effects) &&
        effects == collect(e.offset:(e.offset + e.size - 1))
end

const _RK_CENTERING_NOT_WHOLE = "its cells are not one whole identity-transformed " *
    "latent array, the unit `jax_source`'s `cells` take"

# ---- Random-effect blocks ----------------------------------------------------

# A slope's multiplier in the predictor: a data column or named model value by
# name, or a factor's indicator `brm_dummy(column, level)` of one fitted level as
# `(; column, level)`. `nothing` for any other expression.
_rk_centering_multiplier(ex::Symbol) = ex
_rk_centering_multiplier(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === :brm_dummy &&
    ex.args[2] isa Symbol && ex.args[3] isa Union{Integer,AbstractString} ?
    (; column=ex.args[2], level=ex.args[3]) : nothing

# The program name a multiplier reads, that name mapped by `f`, its expression
# over the program's rows, and its value on the named values `values`.
_rk_centering_multiplier_source(c::Symbol) = c
_rk_centering_multiplier_source(c::NamedTuple) = c.column
_rk_centering_multiplier_map(f, c::Symbol) = f(c)
_rk_centering_multiplier_map(f, c::NamedTuple) = (; c..., column=f(c.column))
_rk_centering_multiplier_expr(c::Symbol) = c
_rk_centering_multiplier_expr(c::NamedTuple) = Expr(:call, :brm_dummy, c.column, c.level)
_rk_centering_multiplier_value(c::Symbol, values) = Float64.(values[c])
_rk_centering_multiplier_value(c::NamedTuple, values) = brm_dummy(values[c.column], c.level)
# The names a term's own column and its grouping's joint design read.
_rk_centering_term_reads(t) = Symbol[_rk_centering_multiplier_source(c)
    for c in (t.read.column, (t.joint === nothing ? () : t.joint.columns)...) if c !== nothing]

# How the program reads term `k` of a block: `R = B[L, k]` or `R = B[L, k] .* C`,
# or that read as one summand of `R` (a grouping's several columns on one
# predictor, `R = B[L, 1] .+ B[L, 2] .* x`), with `L` a level index computed by
# `brm_level_indices` and `C` a multiplier `_rk_centering_multiplier` reads
# (`column`, `nothing` for an intercept). Only a data column or its indicator can
# enter the data-only projection. `nothing` when it reads the term otherwise.
function _rk_centering_ranef_read_in(assignments, binding::Symbol, k::Int=1)
    found = nothing
    for (name, rhs) in assignments, summand in _rk_centering_summands(rhs)
        column = nothing
        ref = summand
        if Meta.isexpr(summand, :call, 3) && summand.args[1] === :.*
            column = _rk_centering_multiplier(summand.args[3])
            column === nothing || (ref = summand.args[2])
        end
        Meta.isexpr(ref, :ref, 3) && ref.args[1] === binding && ref.args[3] == k &&
            ref.args[2] isa Symbol || continue
        found === nothing || return nothing   # read twice: not this simple form
        found = (; name, level=ref.args[2], column)
    end
    found === nothing && return nothing
    index = get(assignments, found.level, nothing)
    Meta.isexpr(index, :call) && index.args[1] === :brm_level_indices || return nothing
    # The multiplier is also part of the public design metadata. Keep it
    # even if the row map needs no projection (including a zero location).
    found
end
_rk_centering_ranef_read(cx::_RKCenteringContext, binding::Symbol, k::Int=1) =
    _rk_centering_ranef_read_in(cx.assignments, binding, k)

# The level table a block's call reads its levels from (`b ~ f(g_fit_levels)`),
# when it is a fitted level table.
function _rk_centering_level_table(cx::_RKCenteringContext, binding::Symbol)
    call = get(cx.calls, binding, nothing)
    (call === nothing || length(call.args) < 2) && return nothing
    table = call.args[2]
    table isa Symbol || return nothing
    rhs = get(cx.assignments, table, nothing)
    Meta.isexpr(rhs, :call) && rhs.args[1] in (:brm_fit_levels, :brm_joint_fit_levels) ?
        table : nothing
end

# The population summands of the sum `read` is a summand of: population
# components `S ~ f(X, ...)` whose coefficients `S.beta_pop[j]` RK's records
# name, a predictor's column `P = J[:, t]` of a joint block `J ~ f(X, ncoef,
# ntargets, ...)` over a design several predictors share, whose coefficients
# `J.beta_pop[j, t]` RK's records name (`_rk_ast_joint_population!`), scalar
# intercepts (an implicit constant design column), and factor reads `V[I]` of a
# `:population_block` coefficient `D` (`V` is `D` or `vcat(0.0, D)`) at integer
# codes `I`. A component's `column` is its predictor's column `t` of a joint
# block's coefficients, `nothing` for coefficients of its own. Its `slots` are
# the design columns with population records, not necessarily all `ncoef` columns.
function _rk_centering_population_in(assignments, calls, records, entries, read::Symbol;
                                     entry_name=identity, members=1)
    sums = [rhs for rhs in values(assignments) if read in _rk_centering_summands(rhs)]
    length(sums) == 1 || return nothing
    components = NamedTuple[]
    factors = NamedTuple[]
    sampled = x -> _rk_centering_sampled(entries, entry_name, x)
    for s in _rk_centering_summands(only(sums))
        if s isa Symbol && any(r -> r.kind === :population &&
                r.declaration === s && isempty(get(r, :index, ())) &&
                r.coefficient === :Intercept, records)
            # The row map uses only unbounded population coordinates.
            entries[entry_name(s)].transform === :identity || continue
            push!(components, (; call=s, design=nothing, declaration=s, ncoef=1,
                                 column=nothing, slots=1:1, split=nothing, columns=nothing))
        elseif s isa Symbol && haskey(calls, s)
            # A layout entry holds `members` × the design's width coefficients.
            width = declaration -> let e = get(entries, entry_name(declaration), nothing)
                e === nothing || e.size % members != 0 ? nothing : e.size ÷ members
            end
            # Coefficients with laws of their own are one scalar entry each.
            split_width = call -> let j = 0
                while haskey(entries, entry_name(Symbol(call, ".beta_pop_", j + 1)))
                    j += 1
                end
                j
            end
            component = _rk_centering_component_in(calls, records, s, nothing; width,
                                                   split_width)
            component === nothing && continue
            component === false && return nothing
            component = _rk_centering_data_slots(assignments, calls, entries, component;
                                                 entry_name, sampled)
            component isa AbstractString && return component
            isempty(component.slots) && continue
            push!(components, component)
        elseif s isa Symbol && Meta.isexpr(get(assignments, s, nothing), :ref, 3)
            component = _rk_centering_joint_column_in(assignments, calls, records, s)
            component === nothing && continue
            component === false && return nothing
            component = _rk_centering_data_slots(assignments, calls, entries, component;
                                                 entry_name, sampled)
            component isa AbstractString && return component
            isempty(component.slots) && continue
            push!(components, component)
        elseif Meta.isexpr(s, :ref, 2) && s.args[2] isa Symbol
            vector, codes = s.args
            declaration, offset = vector isa Symbol ? (vector, 0) :
                Meta.isexpr(vector, :call, 3) && vector.args[1] === :vcat &&
                    vector.args[2] == 0.0 && vector.args[3] isa Symbol ?
                    (vector.args[3], 1) : (nothing, 0)
            declaration === nothing && continue
            any(r -> r.kind === :population_block && r.declaration === declaration,
                records) || continue
            # A component's program calls the index helper by a name of its own.
            haskey(assignments, codes) &&
                _rk_centering_data_only(assignments, calls, sampled, codes) || return nothing
            push!(factors, (; declaration, vector, codes, offset))
        end
    end
    (; components, factors)
end
_rk_centering_population(cx::_RKCenteringContext, read::Symbol) =
    _rk_centering_population_in(cx.assignments, cx.calls, cx.records, cx.entries, read)

# The component of a population summand `s = J[:, t]`: predictor `t`'s column of
# the joint block `J ~ f(X, ncoef, ntargets, ...)` whose coefficients RK's
# records name `J.beta_pop[j, t]`. `nothing` when `s` is not such a column (or
# its coefficients are not population coordinates), `false` when it is one in
# a form the bridge does not read.
function _rk_centering_joint_column_in(assignments, calls, records, s::Symbol)
    rhs = assignments[s]
    joint, colon, t = rhs.args
    joint isa Symbol && colon === :(:) && t isa Integer && haskey(calls, joint) ||
        return nothing
    _rk_centering_component_in(calls, records, joint, Int(t))
end

# The component of the population call `call ~ f(X, ncoef, ...)` (`column`
# `nothing`), or of predictor `column`'s column of a joint block `call ~ f(X,
# ncoef, ntargets, ...)`. The adaptive inventory includes coefficients whose
# priors come from an R2D2 budget. `slots` keeps the recorded coefficients'
# columns of the full design, and `ncoef` is the design's width. `nothing` when
# no record names the coefficients, `false` when the bridge cannot read them.
# `width(declaration)` gives the width from the layout when the call states it
# as an expression (`size(X, 2)` for a design of matrix columns).
function _rk_centering_component_in(calls, records, call::Symbol, column;
                                    width=Returns(nothing), split_width=Returns(0))
    declaration = Symbol(call, ".beta_pop")
    indices = [r.index for r in records if r.kind === :population &&
               r.declaration === declaration]
    column === nothing || filter!(i -> length(i) == 2 && last(i) == column, indices)
    isempty(indices) && column === nothing &&
        return _rk_centering_split_component_in(calls, records, call, split_width)
    isempty(indices) && return nothing
    all(i -> length(i) == (column === nothing ? 1 : 2), indices) || return false
    slots = sort!(Int[first(i) for i in indices])
    args = calls[call].args
    design = args[2]
    ncoef = length(args) >= 3 && args[3] isa Integer ? Int(args[3]) : width(declaration)
    design isa Symbol && ncoef !== nothing && allunique(slots) &&
        all(j -> 1 <= j <= ncoef, slots) || return false
    (; call, design, declaration, ncoef, column, slots, split=nothing, columns=nothing)
end

# The component of `call ~ f(X)` whose coefficients have laws of their own, as
# a bound on one of them emits it: each is a scalar `call.beta_pop_<j>`, named
# by its own `:population` record (`split[j]`), and `split_width(call)` counts
# the design's columns from the layout. `nothing` when no record names one.
function _rk_centering_split_component_in(calls, records, call::Symbol, split_width)
    prefix = string(call, ".beta_pop_")
    split = Dict{Int,Symbol}()
    for r in records
        r.kind === :population && isempty(get(r, :index, ())) || continue
        name = String(r.declaration)
        startswith(name, prefix) || continue
        j = tryparse(Int, name[ncodeunits(prefix)+1:end])
        j === nothing || (split[j] = r.declaration)
    end
    isempty(split) && return nothing
    args = calls[call].args
    design = args[2]
    ncoef = split_width(call)
    slots = sort!(collect(keys(split)))
    design isa Symbol && ncoef > 0 && all(j -> 1 <= j <= ncoef, slots) || return false
    (; call, design, declaration=nothing, ncoef, column=nothing, slots, split, columns=nothing)
end

# Whether program value `x` is sampled: a layout entry of its own, or the
# root of one (`f` of `f.z`).
function _rk_centering_sampled(entries, entry_name, x::Symbol)
    haskey(entries, entry_name(x)) && return true
    root = string(entry_name(x), ".")
    any(k -> startswith(String(k), root), keys(entries))
end

# Whether program value `x` reads data alone: a program input, or a main-block
# assignment whose right-hand side reads data alone. A submodel call, a sampled
# value or anything reading one is not, such as a gathered latent field
# `f_on = f[pos_on]` or a covariate computed from parameters.
function _rk_centering_data_only(assignments, calls, sampled, x, seen=Dict{Symbol,Bool}())
    if x isa Expr
        Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode &&
            return _rk_centering_data_only(assignments, calls, sampled, x.args[1], seen)
        return all(a -> _rk_centering_data_only(assignments, calls, sampled, a, seen), x.args)
    end
    x isa Symbol || return true
    haskey(seen, x) && return seen[x]
    (haskey(calls, x) || sampled(x)) && return (seen[x] = false)
    seen[x] = true
    rhs = get(assignments, x, nothing)
    seen[x] = rhs === nothing || _rk_centering_data_only(assignments, calls, sampled, rhs, seen)
end

# A design column the bridge reads on the program's data: a named data value,
# or the intercept column `ones(length(rows))`. Its value, given the named
# values `values`, and the names it reads; `nothing` for any other column.
function _rk_centering_column_reads(a)
    a isa Symbol && return (a,)
    Meta.isexpr(a, :call, 2) && a.args[1] === :ones && Meta.isexpr(a.args[2], :call, 2) &&
        a.args[2].args[1] === :length && a.args[2].args[2] isa Symbol &&
        return (a.args[2].args[2],)
    nothing
end
_rk_centering_column_value(a::Symbol, values) = Float64.(values[a])
_rk_centering_column_value(a::Expr, values) = ones(length(values[a.args[2].args[2]]))

# Component `c` restricted to the slots native adaptive centring projects: an
# unbounded coefficient (a scalar of the split form may be bounded) whose design
# column reads data alone. A design `X = hcat(columns...)` that reads a model
# value keeps its data columns in `columns` (`nothing` for a model value), and
# the locations project on them, with a zero column in place of each model
# value. A reason when the design reads model values in a form the bridge does
# not split into columns.
function _rk_centering_data_slots(assignments, calls, entries, c; entry_name, sampled)
    slots = collect(c.slots)
    c.split === nothing ||
        filter!(j -> entries[entry_name(c.split[j])].transform === :identity, slots)
    columns = nothing
    if c.design isa Symbol && !_rk_centering_data_only(assignments, calls, sampled, c.design)
        rhs = get(assignments, c.design, nothing)
        Meta.isexpr(rhs, :call) && rhs.args[1] in (:hcat, :(Base.hcat)) &&
                length(rhs.args) - 1 == c.ncoef ||
            return "its population design `$(c.design)` reads a model value in a form " *
                "the bridge does not split into data columns"
        columns = Any[_rk_centering_data_only(assignments, calls, sampled, a) ? a : nothing
                      for a in rhs.args[2:end]]
        all(a -> a === nothing || _rk_centering_column_reads(a) !== nothing, columns) ||
            return "its population design `$(c.design)` reads a model value beside a data " *
                "column the bridge does not read"
        filter!(j -> columns[j] !== nothing, slots)
    end
    (; c..., slots, columns)
end

# The design component `c`'s location weights project on, as a program
# expression over the rows of `level`, and its value on the program's data.
_rk_centering_design_expr(c, level) = c.design === nothing ?
    Expr(:call, :ones, Expr(:call, :length, level), 1) :
    c.columns === nothing ? c.design :
    Expr(:call, :hcat, (a === nothing ? Expr(:call, :zeros, Expr(:call, :length, level)) : a
                        for a in c.columns)...)
function _rk_centering_design_value(c, values, level)
    c.design === nothing && return ones(length(level), 1)
    c.columns === nothing && return values[c.design]
    reduce(hcat, [a === nothing ? zeros(length(level)) : _rk_centering_column_value(a, values)
                  for a in c.columns])
end
# The named values that design reads.
_rk_centering_design_reads(c) = c.design === nothing ? Symbol[] :
    c.columns === nothing ? Symbol[c.design] :
    Symbol[r for a in c.columns if a !== nothing for r in _rk_centering_column_reads(a)]

# The recorded coordinates in design order. Check the names against the layout
# before using the slots, including the column-major stride of a joint block.
function _rk_centering_component_coordinates(cx::_RKCenteringContext, c)
    if c.split !== nothing
        coordinates = Int[]
        for j in c.slots
            e = get(cx.entries, c.split[j], nothing)
            e !== nothing && e.size == 1 && cx.names[e.offset] == String(c.split[j]) ||
                return "population coefficient `$(c.split[j])` is not a scalar coordinate"
            push!(coordinates, e.offset)
        end
        return coordinates
    end
    e = cx.entries[c.declaration]
    if c.column === nothing
        if c.design === nothing
            e.size == 1 || return "population intercept `$(c.declaration)` is not a scalar"
            return [e.offset]
        end
        e.size == c.ncoef || return "population coefficients `$(c.declaration)` have " *
            "$(e.size) coordinates for $(c.ncoef) design columns"
        coordinates = [e.offset + j - 1 for j in c.slots]
        all(cx.names[i] == "$(c.declaration).$j" for (j, i) in zip(c.slots, coordinates)) ||
            return "population coefficients `$(c.declaration)` do not match their recorded slots"
        return coordinates
    end
    t = c.column
    coordinates = [e.offset + (t - 1) * c.ncoef + j - 1 for j in c.slots]
    e.size % c.ncoef == 0 && 1 <= t <= e.size ÷ c.ncoef &&
        all(cx.names[i] == "$(c.declaration).$j.$t" for (j, i) in zip(c.slots, coordinates)) ||
        return "joint population coefficients `$(c.declaration)` are not packed " *
            "coefficients × predictors as their records name them"
    coordinates
end

# Component `c`'s summands of a level location, given its least-squares
# `weights` (levels × design columns): the weights times the coefficients the
# native rows read. A joint block contributes its predictor's column. Each
# recorded slot enters through its own design column.
function _rk_centering_component_summands(c, weights)
    c.split === nothing || return Any[Expr(:call, :.*, Expr(:ref, weights, :(:), j),
        _rk_centering_path(c.split[j])) for j in c.slots]
    coefficient = c.column === nothing ? _rk_centering_path(c.declaration) :
        Expr(:ref, _rk_centering_path(c.declaration), :(:), c.column)
    c.design === nothing &&
        return Any[Expr(:call, :.*, Expr(:call, :vec, weights), coefficient)]
    length(c.slots) == c.ncoef && return Any[Expr(:call, :*, weights, coefficient)]
    Any[Expr(:call, :.*, Expr(:ref, weights, :(:), j), Expr(:ref, coefficient, j))
        for j in c.slots]
end

# A term of a joined `|ID|` block (its record has `joint_columns`), located as
# its native rows locate it: the one matched coefficient every level reads at
# weight 1, with nothing projected. `nothing` for a block that is not joined, or
# whose rows locate the term otherwise (the projection then reads them, and
# `_rk_centering_check_weights` compares the two).
function _rk_centering_joined_matched(cx::_RKCenteringContext, b, margin, cells)
    record = _rk_centering_ranef_record(cx, b.binding)
    record !== nothing && haskey(record, :joint_columns) || return nothing
    i = _rk_centering_matched_alone(cells)
    i == 0 ? nothing : _rk_centering_matched(cx, margin, i)
end

# The one coefficient every cell's location reads, at weight 1 and with nothing
# else; 0 when the cells read none, another term, or different coefficients.
function _rk_centering_matched_alone(cells)
    i = first(cells).location.coefficient
    i != 0 && all(c -> c.location.coefficient == i && isempty(c.location.terms), cells) ?
        i : 0
end

# The population design columns whose weights adaptive centring fixes, for a term
# with the cells `cells`: the coefficients any term of its grouping is matched
# with on its predictor, the term's own at 1 and the others at 0
# (`brm_fixed_weight`). `covered` gives each coefficient's component and column.
function _rk_centering_fixed_columns(rows, cells, covered)
    (; group, margin, location) = first(cells)
    # Cells of other families can have no group or margin.
    matched = Set(c.location.coefficient for c in rows.cells if
        get(c, :group, nothing) == group && get(c, :margin, nothing) !== nothing &&
        c.margin.predictor === margin.predictor)
    [(; covered[i].k, covered[i].j, weight=i == location.coefficient ? 1.0 : 0.0)
     for i in sort!(collect(matched)) if i != 0 && haskey(covered, i) &&
        covered[i].kind === :component]
end
_rk_centering_fix_weights(fix, fixed, k, weights) =
    foldl((w, f) -> f.k == k ? fix(w, f.j, f.weight) : w, fixed; init=weights)
_rk_centering_fix_weights_expr(t, k, weights) = _rk_centering_fix_weights(
    (w, j, value) -> Expr(:call, :brm_fixed_weight, w, j, value), t.fixed, k, weights)

function _rk_centering_matched(cx::_RKCenteringContext, margin, i)
    # Use the record's indices, including both axes of a joint block.
    for r in cx.records
        r.kind === :population && r.predictor === margin.predictor &&
            r.coefficient === margin.coefficient || continue
        index = get(r, :index, ())
        name = isempty(index) ? String(r.declaration) :
            string(r.declaration, ".", join(index, "."))
        name == cx.names[i] && cx.entries[r.declaration].transform === :identity || continue
        path = _rk_centering_path(r.declaration)
        return isempty(index) ? path : Expr(:ref, path, index...)
    end
    return "its matched coefficient `$(cx.names[i])` is not an unbounded population value"
end

# The level design adaptive centring projects term `k` of block `b` on: every
# random-effect column of `b`'s grouping on `predictor` (`_adaptive_grouping_
# designs`: ordinary and R2D2-scaled blocks, a correlated block's terms and
# `||` blocks included, in record and term order), as the columns the
# program reads them by (`nothing` for an intercept), and term `k`'s position
# `m` among them. `nothing` for the grouping's only column (the one-column
# projection), a reason when the program reads a column otherwise. A stratified
# or multi-membership block on the grouping is no column of that design.
function _rk_centering_joint_design_in(assignments, records, target_binding, group, k, predictor, read)
    columns = Any[]
    m = 0
    for r in records
        r.kind in (:ranef, :r2d2_ranef) && r.group == group || continue
        binding = _rk_adaptive_binding(r)
        for (j, margin) in enumerate(get(r, :margins, ()))
            first(margin) === predictor || continue
            other = _rk_centering_ranef_read_in(assignments, binding, j)
            other === nothing && return "its grouping `$(group)` has a random-effect " *
                "column on `$predictor` the program reads in a form the bridge does not parse"
            other.level === read.level || return "its grouping `$(group)`'s " *
                "columns on `$predictor` read different level indices"
            push!(columns, other.column)
            binding === target_binding && j == k && (m = length(columns))
        end
    end
    m == 0 && return "its term is not among its grouping's random-effect columns on " *
        "`$predictor`"
    length(columns) == 1 ? nothing : (; columns, m)
end
_rk_centering_joint_design(cx::_RKCenteringContext, b, k, predictor, read) =
    _rk_centering_joint_design_in(cx.assignments, cx.records, b.binding, b.group, k, predictor, read)

_rk_centering_weighted(weight, ex) = weight == 1 ? ex : Expr(:call, :*, Float64(weight), ex)

# Transforms whose program value `v` an atom reads as `log v`: a positive scale
# sampled as `exp` of its coordinate (a linear atom), or within bounds (a
# bounded atom). Reading the value, rather than the coordinate, keeps a nonzero
# lower bound out of `log(scale)`.
const _RK_CENTERING_POSITIVE = (:exp, :floored, :logistic, :interval, :bounded)

# A block term's log scale, the rows' atoms `(; constant, linear, unit, simplex,
# bounded)` (the `adaptive_centering_cells` map), as a program expression that
# reads the constrained values the atoms' coordinates hold: `log v` for a
# positive scale, `log v` and `log1p(-v)` for a unit-interval value (an R2D2
# `R2`), `log(phi[entry])` for a simplex share. Every such value is a shared
# parameter, never a cell. A reason string when an atom names another form.
function _rk_centering_log_scale(cx::_RKCenteringContext, ls)
    parts = Any[]
    ls.constant == 0 || push!(parts, Float64(ls.constant))
    for a in Iterators.flatten((ls.linear, ls.bounded))
        v = _rk_centering_coordinate(cx, a.coordinate)
        v !== nothing && v.transform in _RK_CENTERING_POSITIVE ||
            return "its scale coordinate does not name a positive program value"
        push!(parts, _rk_centering_weighted(a.weight, Expr(:call, :log, v.expr)))
    end
    for a in ls.unit
        v = _rk_centering_coordinate(cx, a.coordinate)
        v !== nothing && v.transform in (:logistic, :interval) ||
            return "its scale reads a coordinate that is not a unit-interval program value"
        a.log_weight == 0 ||
            push!(parts, _rk_centering_weighted(a.log_weight, Expr(:call, :log, v.expr)))
        a.log1m_weight == 0 || push!(parts, _rk_centering_weighted(a.log1m_weight,
            Expr(:call, :log1p, Expr(:call, :-, v.expr))))
    end
    for a in ls.simplex
        v = _rk_centering_coordinate(cx, first(a.coordinates))
        v === nothing && return "its scale reads a simplex the layout does not name"
        e = cx.entries[v.entry]
        e.transform === :simplex && a.coordinates == collect(e.offset:(e.offset + e.size - 1)) ||
            return "its scale reads a share that is not one whole simplex program value"
        push!(parts, _rk_centering_weighted(a.weight, Expr(:call, :log,
            Expr(:ref, _rk_centering_path(v.entry), a.entry))))
    end
    isempty(parts) ? 0.0 : length(parts) == 1 ? only(parts) : Expr(:call, :+, parts...)
end

function _rk_centering_rw(cx::_RKCenteringContext, rows, b, ids)
    record = get(cx.walks, b.binding, nothing)
    record === nothing && return "its walk record is not available"
    record.sum_to_zero && return "a sum-to-zero walk's path, not independent innovations"
    latent = Symbol(record.declaration, ".", record.locals.z)
    _rk_centering_whole(cx, latent, [rows.cells[i].effect for i in ids]) ||
        return _RK_CENTERING_NOT_WHOLE
    # The walk submodel names the same physical SD whether it draws it or
    # computes it from a caller's values. Keep that computation in the graph.
    sigma = Symbol(record.declaration, ".", record.locals.sigma)
    log_scale = Expr(:call, :log, _rk_centering_path(sigma))
    # Each innovation has prior N(0, sigma); the partial sums couple their
    # likelihood, but neither endpoint reads another innovation.
    (; kind=:rw, b, ids, latent, log_scale, record, plate=nothing)
end

# The record of a block the bridge reads: an ordinary block (Gaussian or
# Student-t, sampled, bounded or known scales and correlation) or an R2D2-scaled
# one, whose derived scales enter as the rows' atoms.
function _rk_centering_ranef_record(cx::_RKCenteringContext, binding::Symbol)
    i = findfirst(r -> r.kind in (:ranef, :r2d2_ranef) &&
                       _rk_adaptive_binding(r) === binding, cx.records)
    i === nothing ? nothing : cx.records[i]
end

# Term `k`'s location over its cells `cells` (in level order): `nothing` for a
# term centred on 0, else how the program reads the term and the population
# coefficients the location projects on each level's design, or a reason.
function _rk_centering_term_location(cx::_RKCenteringContext, rows, b, k, cells, table)
    reads = Set{Int}(j for c in cells for j in Iterators.flatten(((c.location.coefficient,),
        (t.coordinate for t in c.location.terms))) if j != 0)
    read = _rk_centering_ranef_read(cx, b.binding, k)
    isempty(reads) && return (; k, read, population=nothing, joint=nothing, matched=nothing)
    read === nothing && return "the program reads the block in a form the bridge " *
        "does not parse (not `b[level, $k]` or `b[level, $k] .* column`)"
    table === nothing && return "its levels are not read from a fitted level table"
    margin = cells[1].margin
    margin === nothing && return "its cells name no margin whose population the " *
        "location reads"
    predictor = margin.predictor
    # An `|ID|` block joined by label over predictors on different row sets
    # (`(1 | p | a_g)` beside `(1 | p | b_g)`) has no one set of row codes, so
    # the native rows project nothing on its levels (`_rk_adaptive_group_rows`):
    # each term is centred on its matched coefficient alone, at every level,
    # including the levels its predictor has no rows of. Read that coefficient.
    matched = _rk_centering_joined_matched(cx, b, margin, cells)
    matched === nothing || return matched isa AbstractString ? matched :
        (; k, read, population=nothing, joint=nothing, matched)
    joint = _rk_centering_joint_design(cx, b, k, predictor, read)
    joint isa AbstractString && return joint
    # A model-valued slope has no fitted numerical design. The row map then
    # gives each term its matching coefficient alone (or zero above). Reading
    # the slope's multiplier here could make the endpoint depend on another
    # charted latent, even for the intercept of the same grouping.
    columns = joint === nothing ? (read.column,) : joint.columns
    if any(c -> c !== nothing &&
            !haskey(cx.rk.plan.columns, _rk_centering_multiplier_source(c)), columns)
        i = first(cells).location.coefficient
        i != 0 && all(c -> c.location.coefficient == i && isempty(c.location.terms), cells) ||
            return "its location projects other terms onto a model-valued random-effect " *
                "column on `$predictor`, which has no data-only design"
        matched = _rk_centering_matched(cx, margin, i)
        matched isa AbstractString && return matched
        return (; k, read, population=nothing, joint=nothing, matched)
    end
    population = _rk_centering_population(cx, read.name)
    population isa AbstractString && return population
    population === nothing && return "the program's population summands are not in " *
        "a form the bridge reads"
    covered = Dict{Int,Any}()
    for (i, c) in enumerate(population.components)
        coordinates = _rk_centering_component_coordinates(cx, c)
        coordinates isa AbstractString && return coordinates
        for (j, x) in zip(c.slots, coordinates)
            transform = cx.entries[c.split === nothing ? c.declaration : c.split[j]].transform
            covered[x] = (; kind=:component, k=i, j, transform)
        end
    end
    for (i, f) in enumerate(population.factors)
        e = cx.entries[f.declaration]
        for l in 1:e.size
            covered[e.offset + l - 1] = (; kind=:factor, k=i, code=l + f.offset, e.transform)
        end
    end
    for j in sort!(collect(reads))
        haskey(covered, j) || return "its location reads `$(cx.names[j])`, which is " *
            "not a population coefficient the bridge expresses"
    end
    for (j, c) in covered
        c.transform === :identity || return "the population coefficient " *
            "`$(cx.names[j])` its location would read is not an unbounded coordinate"
    end
    (; k, read, population, covered, joint, matched=nothing,
        fixed=_rk_centering_fixed_columns(rows, cells, covered))
end

# `log L[k, k]` of a correlated block's correlation factor, per term: 0 for the
# first term and a one-term block; the program's factor `L` where it is
# sampled; constants from the rows' canonical partial correlations `cpc` where it
# is known (Stan's `cholesky_factor_corr`: `L[k, k]^2 = prod(1 - cpc^2)` over row
# `k`'s entries). `nothing` when neither describes the block's factor.
function _rk_centering_log_diagonal(cx::_RKCenteringContext, b, record)
    K = b.n_terms
    out = Any[0.0 for _ in 1:K]
    K == 1 && return out
    if !isempty(b.correlation.free)
        L = get(record, :L, nothing)
        L === nothing && return nothing
        e = get(cx.entries, L, nothing)
        e !== nothing && b.correlation.free == collect(e.offset:(e.offset + e.size - 1)) ||
            return nothing
        for k in 2:K
            out[k] = Expr(:call, :log, Expr(:ref, _rk_centering_path(L), k, k))
        end
    elseif length(b.correlation.cpc) == K * (K - 1) ÷ 2
        for k in 2:K
            first = (k - 1) * (k - 2) ÷ 2
            out[k] = sum(log1p(-b.correlation.cpc[first + j]^2) for j in 1:(k - 1)) / 2
        end
    else
        return nothing
    end
    out
end

# A random-effect block's cells as one chart cell over its standardized draws
# `z` (levels × terms). Cell `(g, k)` has prior `N(0, 1)` in `z` and maps to the
# effect `loc[g, k] + C[k, k] * z[g, k] + m[g, k]`, with `C = r_g * diag(τ) * L`
# (`adaptive_centering_cells`' map) and `m` the mean the level's earlier terms
# contribute. The chart's endpoints are `loc` (the population summands
# projected on each level's design) and `log C[k, k] = log τ_k + log L[k, k] +
# log r_g`: the rows' log scale. `m` reads the same latent's earlier terms, which
# no cell endpoint may (RKPPL refuses a cell that reads itself, PreWarmupHMC an
# endpoint that is not a shared parameter). So a correlated block's charted
# coordinate at `c = 1` is `loc + C[k, k] * z`, the native centred coordinate
# less `m`, whose prior given the shared parameters is exactly
# `N(loc, C[k, k]^2)`, independently over cells. The optional column
# features expose `m` separately, leaving both endpoints unchanged.
function _rk_centering_ranef(cx::_RKCenteringContext, rows, b, ids)
    record = _rk_centering_ranef_record(cx, b.binding)
    record === nothing && return "its random-effect record is not an ordinary or " *
        "R2D2-scaled block"
    latent = Symbol(record.z)
    # The latent's packed order: levels within each term (column-major `z`).
    ids = sort(ids; by=i -> rows.cells[i].effect)
    cells = rows.cells[ids]
    _rk_centering_whole(cx, latent, [c.effect for c in cells]) ||
        return _RK_CENTERING_NOT_WHOLE
    K, G = b.n_terms, b.n_levels
    # Cell `(g, k)` is `z[g, k]`, the program's level `g` (its mixing weight
    # `w[g]` and its row of the level weights).
    length(ids) == G * K &&
        all(c.term == (i - 1) ÷ G + 1 && c.level_index == mod1(i, G)
            for (i, c) in enumerate(cells)) ||
        return "its cells are not the latent's levels × terms in packed order"
    any(c -> !isempty(c.location.containers), cells) && return "centred on the cells " *
        "of a containing grouping (nested cells)"
    any(c -> !isempty(c.location.walks), cells) && return "centred on rw walk cells " *
        "(nested cells)"
    any(c -> any(t -> t.log_scale != 0, c.location.terms), cells) && return "centred " *
        "on a sum-to-zero rw walk's path, scaled by the walk's SD"
    log_scale = Any[]
    for k in 1:K
        ls = _rk_centering_log_scale(cx, b.log_scales[k])
        ls isa AbstractString && return ls
        push!(log_scale, ls)
    end
    log_diagonal = _rk_centering_log_diagonal(cx, b, record)
    log_diagonal === nothing && return "its correlation factor is neither the " *
        "program's sampled `L` nor a known correlation the rows state"
    mixing = nothing
    if !isempty(b.mixing)
        mixing = get(record, :mixing, nothing)
        e = mixing === nothing ? nothing : get(cx.entries, mixing, nothing)
        e !== nothing && e.transform === :exp &&
            b.mixing == collect(e.offset:(e.offset + e.size - 1)) ||
            return "its Student-t mixing weights are not one program value `w` " *
                "sampled as `exp` of the rows' coordinates"
    end
    table = _rk_centering_level_table(cx, b.binding)
    # A correlated or Student-t block's log scale differs by term or level, so
    # its endpoints are levels × terms arrays, sized by the fitted level table.
    (K > 1 || mixing !== nothing) && table === nothing &&
        return "its levels are not read from a fitted level table"
    terms = NamedTuple[]
    for k in 1:K
        t = _rk_centering_term_location(cx, rows, b, k, cells[((k - 1) * G + 1):(k * G)], table)
        t isa AbstractString && return t
        push!(terms, merge(t, (; ids=ids[((k - 1) * G + 1):(k * G)])))
    end
    level_indices = _rk_centering_level_indices(terms)
    (; kind=:ranef, b, ids, latent, record, log_scale, log_diagonal, mixing, table, terms,
       level_index=_rk_centering_common_level(level_indices), level_indices,
       plate=nothing, sub=nothing, n_terms=K, featured=())
end

# The per-row level index each term of a block reads its levels through
# (`nothing` for a term the program reads in no parsed form, centred on 0). An
# `|ID|` block shared by predictors on different row sets, `(1 | p | a_g)`
# beside `(1 | p | b_g)`, reads one per predictor, each into the block's joint
# level table; every location definition and weight check reads its own term's.
_rk_centering_level_indices(terms) =
    Tuple(t.read === nothing ? nothing : t.read.level for t in terms)

# The one level index all of a block's terms read, or `nothing` when they read
# several (predictors on different row sets) or none.
function _rk_centering_common_level(level_indices)
    read = unique(l for l in level_indices if l !== nothing)
    length(read) == 1 ? only(read) : nothing
end

# Use the same namespace for endpoints and features. Expressions refer to
# the record's local names until the definition is attached to its plate.
function _rk_centering_ranef_define!(defs, cx, p, key, base, rhs, doc)
    stem = string(base, "_", key)
    if p.plate === nothing
        name = lhs = _rk_centering_name!(cx, stem)
    else
        name = _rk_centering_member_name!(p.sub, stem)
        lhs = Expr(:., Expr(:ref, p.plate, p.sub.ivar), QuoteNode(name))
        rhs = _rk_centering_plate_expr(p.sub, p.sub.ivar, rhs)
    end
    push!(defs, _rk_documented_definition(Expr(:(=), lhs, rhs),
        _RKDefinitionDoc(doc, LineNumberNode(0, Symbol("BayesianRegressionModels/src/rk_centering_cells.jl")))))
    name
end

# Term k gets a vector over levels. Read fixed columns of z directly: a
# product with the whole matrix would also read the term being charted.
function _rk_centering_cross_terms!(defs, cx, p, key)
    K = p.n_terms
    K == 1 && return (nothing,)
    z = _rk_centering_path(p.record.z)
    corr = p.b.correlation
    L = isempty(corr.free) ? _adaptive_cholesky_from_cpc(identity, corr.cpc, K) :
        _rk_centering_path(p.record.L)
    entry(k, j) = isempty(corr.free) ? L[k, j] : Expr(:ref, L, k, j)
    ntuple(K) do k
        k == 1 && return nothing
        terms = [Expr(:call, :.*, entry(k, j), Expr(:ref, z, :(:), j)) for j in 1:k-1]
        shift = length(terms) == 1 ? only(terms) : Expr(:call, :.+, terms...)
        scale = Expr(:call, :exp, p.log_scale[k])
        if p.mixing !== nothing
            weight = Expr(:., :sqrt, Expr(:tuple, _rk_centering_path(p.mixing)))
            scale = Expr(:call, :.*, scale, weight)
        end
        name = _rk_centering_ranef_define!(defs, cx, p, key, "centering_cross_$k",
            Expr(:call, :.*, scale, shift),
            "The contribution of earlier terms to term $k of `$(p.latent)` at each level.")
        p.plate === nothing ? name : Symbol(p.plate, ".", name)
    end
end

# Term `t`'s location at every level, as a program expression: its predictor's
# population summands projected on each level's design (the weights are data-only
# definitions), or its one matched coefficient. `nothing` for a term centred on 0.
function _rk_centering_location_column!(define!, p, t, n_levels)
    t.population === nothing && return t.matched === nothing ? nothing :
        Expr(:call, :.+, Expr(:call, :zeros, n_levels), t.matched)
    level = t.read.level
    ones_column = Expr(:call, :ones, Expr(:call, :length, level))
    design_column(c) = c === nothing ? ones_column : _rk_centering_multiplier_expr(c)
    design = design_column(t.read.column)
    # Several random-effect columns on the predictor: their joint design,
    # the term's weights its column `m` of the joint fit.
    joint = t.joint === nothing ? nothing : define!("centering_design",
        Expr(:call, :hcat, map(design_column, t.joint.columns)...),
        "The random-effect design of `$(p.b.group)` on the predictor term $(t.k) of " *
        "`$(p.latent)` enters (data-only): one column per random-effect term there.")
    summands = Any[]
    for (i, c) in enumerate(t.population.components)
        population_design = _rk_centering_design_expr(c, level)
        described = c.design === nothing ? "the constant intercept column" :
            c.columns === nothing ? "`$(c.design)`'s columns" :
            "`$(c.design)`'s data columns (a model value's column is zero)"
        weights = define!("centering_weights", _rk_centering_fix_weights_expr(t, i,
            joint === nothing ?
            Expr(:call, :brm_level_projection, level, design, population_design, n_levels) :
            Expr(:call, :brm_level_joint_projection, level, joint, t.joint.m,
                 population_design, n_levels)),
            "Least-squares weights of $described on each level's design " *
            "(data-only), the weights of `$(p.latent)`'s cell locations.")
        append!(summands, _rk_centering_component_summands(c, weights))
    end
    for f in t.population.factors
        index = define!("centering_share_index",
            Expr(:call, :brm_level_share_index, level, f.codes, n_levels),
            "The codes of `$(f.declaration)` each level's rows hold (data-only).")
        weights = define!("centering_share_weights", joint === nothing ?
            Expr(:call, :brm_level_share_weights, level, design, f.codes, n_levels) :
            Expr(:call, :brm_level_joint_share_weights, level, joint, t.joint.m,
                 f.codes, n_levels),
            "Least-squares weights of those codes on each level's design (data-only).")
        # `V[index]` gathers the codes' coefficients in the index table's
        # layout (a rank-2 gather; `jax_source` translates it from RK 0.1.463).
        push!(summands, Expr(:call, :vec, Expr(:call, :sum,
            Expr(:parameters, Expr(:kw, :dims, 2)),
            Expr(:call, :.*, weights, Expr(:ref, f.vector, index)))))
    end
    length(summands) == 1 ? only(summands) : Expr(:call, :.+, summands...)
end

# A cell's endpoints may read shared parameters only, so a term whose location
# reads a charted population coefficient has location 0 and that location as a
# centre feature: the sampler charts the coefficients first, then the term about
# its fitted multiple of the feature. One name per term, `nothing` for a term
# whose location stays an endpoint. A one-term block's feature has the latent's
# levels × 1 shape, a term of several one value per level.
function _rk_centering_location_features!(defs, cx, p, key)
    define!(base, rhs, doc) = _rk_centering_ranef_define!(defs, cx, p, key, base, rhs, doc)
    n_levels = p.table === nothing ? nothing : Expr(:call, :length, p.table)
    Tuple(map(enumerate(p.terms)) do (k, t)
        k in p.featured || return nothing
        column = _rk_centering_location_column!(define!, p, t, n_levels)
        define!("centering_location_$k",
            p.n_terms == 1 ? Expr(:call, :reshape, column, :(:), 1) : column,
            "The location of term $k of `$(p.latent)` at each level, which reads " *
            "population coefficients with chart cells of their own.")
    end)
end

# The terms of block `p` whose location reads a coordinate in `charted`. Charted
# latents are whole layout entries, so one coordinate of an entry stands for it.
# A record member's locations read its own coefficients, which have no cells.
function _rk_centering_featured_terms(rows, p, charted)
    p.plate === nothing || return ()
    Tuple(k for (k, t) in enumerate(p.terms) if
        (t.population !== nothing && any(in(charted), keys(t.covered))) ||
        any(id -> _rk_centering_reads_any(rows.cells[id].location, charted), t.ids))
end
_rk_centering_reads_any(location, charted) = location.coefficient in charted ||
    any(term -> term.coordinate in charted, location.terms)

# ---- Population coefficients -------------------------------------------------

# The population latents holding a coefficient with a native row (rows `ids`), as
# chart cells. A chart cell covers a whole latent (PreWarmupHMC's `Target` takes
# every coordinate of a prior site), so a coefficient under a constant scale in
# the same latent, such as an intercept beside R2D2 slopes, enters with its own
# location and log scale. A latent that also holds a coefficient whose prior does
# not compile has no cell. Returns the cells and `(id, coordinate, reason)` of
# what is left out; `id` is 0 for a coefficient without a native row.
function _rk_centering_populations(cx::_RKCenteringContext, rows, ids)
    native = _rk_adaptive_population_cells(cx.rk, _rk_adaptive_layout(cx.rk, cx.names))
    laws = Dict{Int,NamedTuple}()
    for b in native.blocks
        laws[only(b.effects)] = (; margin=(; predictor=b.ranef.binding,
                coefficient=only(b.ranef.levels)), target=b.target_c,
            location=only(b.offset), log_scale=_adaptive_cell_log_scale(only(b.scales)))
    end
    for c in native.constants
        laws[c.coordinate] = (; margin=(; c.predictor, c.coefficient), target=1.0,
            c.location, c.log_scale)
    end
    left_out = Tuple{Int,Int,String}[(0, u.coordinate, u.reason) for u in native.unsupported]
    refused = Dict(u.coordinate => u.reason for u in native.unsupported)
    latents = Symbol[]
    members = Dict{Symbol,Vector{Int}}()
    for id in ids
        latent = _rk_centering_coordinate(cx, rows.cells[id].effect).entry
        haskey(members, latent) || push!(latents, latent)
        push!(get!(Vector{Int}, members, latent), id)
    end
    cells = NamedTuple[]
    for latent in latents
        p = _rk_centering_population_latent(cx, rows, latent, members[latent], laws, refused)
        p isa AbstractString ?
            append!(left_out, ((id, rows.cells[id].effect, p) for id in members[latent])) :
            push!(cells, p)
    end
    cells, left_out
end

function _rk_centering_population_latent(cx::_RKCenteringContext, rows, latent::Symbol, ids, laws,
                                         refused)
    e = cx.entries[latent]
    effects = collect(e.offset:(e.offset + e.size - 1))
    _rk_centering_whole(cx, latent, effects) || return _RK_CENTERING_NOT_WHOLE
    for i in effects
        haskey(laws, i) || return "its latent `$latent` also holds `$(cx.names[i])`, " *
            "which has no cell: " * get(refused, i, "its prior is not one Normal law with " *
            "a constant location")
    end
    member_laws = [laws[i] for i in effects]
    allequal(l.target for l in member_laws) ||
        return "its latent `$latent` holds coefficients in different compiled frames"
    log_scales = Any[]
    for l in member_laws
        ls = l.log_scale isa Real ? Float64(l.log_scale) :
            _rk_centering_log_scale(cx, l.log_scale)
        ls isa AbstractString && return ls
        push!(log_scales, ls)
    end
    by_effect = Dict(rows.cells[id].effect => id for id in ids)
    (; kind=:pop, latent, ids, effects, controls=[get(by_effect, i, nothing) for i in effects],
       margins=Tuple(l.margin for l in member_laws), target=first(member_laws).target,
       locations=Float64[l.location for l in member_laws], log_scales, plate=nothing)
end

# A population cell's endpoints: the constant the coefficients share, else a
# definition of the value they share or of one entry per coefficient.
function _rk_centering_population_definitions!(cx::_RKCenteringContext, p, key)
    defs = Any[]
    endpoint(base, values, doc) = allequal(values) && first(values) isa Real ?
        Float64(first(values)) : _rk_centering_ranef_define!(defs, cx, p, key, base,
            allequal(values) ? first(values) : Expr(:vect, values...), doc)
    location = endpoint("centering_location", p.locations,
        "The prior locations of `$(p.latent)`'s coefficients.")
    log_scale = endpoint("centering_log_scale", p.log_scales,
        "The log prior scales of `$(p.latent)`'s coefficients.")
    defs, location, log_scale
end

# The definitions of a covered block: its weights (data-only), location and log
# scale. Returns the definitions and the endpoint names (or the constant 0.0).
# A walk's and a one-term Gaussian block's log scale is one shared value; a
# correlated or Student-t block's is a levels × terms array, as its location is
# whenever it reads population coefficients.
function _rk_centering_ranef_definitions!(cx::_RKCenteringContext, p, key)
    defs = Any[]
    define!(base, rhs, doc) = _rk_centering_ranef_define!(defs, cx, p, key, base, rhs, doc)
    if p.kind === :rw
        log_scale = define!("centering_log_scale", p.log_scale,
            "The log scale of `$(p.latent)`'s adaptive-centring cells: the log of the walk's SD.")
        return defs, 0.0, log_scale
    end
    K = p.b.n_terms
    n_levels = p.table === nothing ? nothing : Expr(:call, :length, p.table)
    log_scale = if K == 1 && p.mixing === nothing
        # A known scale's log is a constant endpoint.
        only(p.log_scale) isa Real ? Float64(only(p.log_scale)) :
        define!("centering_log_scale", only(p.log_scale),
            "The log scale of `$(p.latent)`'s adaptive-centring cells: the log of the block's scale.")
    else
        per_term = [d == 0 ? s : Expr(:call, :+, s, d)
                    for (s, d) in zip(p.log_scale, p.log_diagonal)]
        by_level = p.mixing === nothing ? Expr(:call, :zeros, n_levels) :
            Expr(:call, :.*, 0.5, Expr(:., :log, Expr(:tuple, _rk_centering_path(p.mixing))))
        define!("centering_log_scale", Expr(:call, :.+,
                Expr(:call, :reshape, by_level, :(:), 1),
                Expr(:call, :reshape, Expr(:vect, per_term...), 1, :(:))),
            "The log scales of `$(p.latent)`'s adaptive-centring cells, levels × terms: " *
            "per term the log of its scale" * (K > 1 ? " and of its correlation " *
            "factor's diagonal entry" : "") * (p.mixing === nothing ? "" :
            ", and per level half the log of its Student-t mixing weight") * ".")
    end
    # A term in `p.featured` reads a charted population coefficient, so its
    # location is a centre feature (`_rk_centering_location_features!`).
    columns = Any[k in p.featured ? nothing :
                  _rk_centering_location_column!(define!, p, t, n_levels)
                  for (k, t) in enumerate(p.terms)]
    all(isnothing, columns) && return defs, 0.0, log_scale
    value = K == 1 ? Expr(:call, :reshape, only(columns), :(:), 1) :
        Expr(:call, :hcat, (c === nothing ? Expr(:call, :zeros, n_levels) : c
                            for c in columns)...)
    location = define!("centering_location", value,
        "The location of `$(p.latent)`'s adaptive-centring cells at each level" *
        (K > 1 ? ", one column per term" : "") * ".")
    defs, location, log_scale
end

# The weights the location definitions compute, evaluated in Julia on the
# program's data with the same helpers, against the rows' map: per level, the
# coefficient at weight 1 and each term at its weight. A difference means the
# rows describe a map these definitions do not compute; the block is skipped.
function _rk_centering_check_weights(cx::_RKCenteringContext, rows, p, values)
    p.kind === :ranef || return nothing
    G = p.b.n_levels
    if p.table !== nothing && haskey(values, p.table)
        n_levels = length(values[p.table])
        n_levels == G || return "its program's level table holds $n_levels levels for " *
            "$G cells"
    end
    for t in p.terms
        why = _rk_centering_check_term_weights(rows, t, values, G)
        why === nothing || return why
    end
    nothing
end

function _rk_centering_check_term_weights(rows, t, values, G)
    t.population === nothing && return nothing
    level = values[t.read.level]
    column(c) = c === nothing ? ones(length(level)) : _rk_centering_multiplier_value(c, values)
    design = column(t.read.column)
    joint = t.joint === nothing ? nothing : reduce(hcat, map(column, t.joint.columns))
    project(X) = joint === nothing ? brm_level_projection(level, design, X, G) :
        brm_level_joint_projection(level, joint, t.joint.m, X, G)
    W = [_rk_centering_fix_weights(brm_fixed_weight, t.fixed, k,
             project(_rk_centering_design_value(c, values, level)))
         for (k, c) in enumerate(t.population.components)]
    for (k, c) in enumerate(t.population.components)
        size(W[k], 2) == c.ncoef || return "`$(c.design)` has $(size(W[k], 2)) " *
            "columns for $(c.ncoef) coefficients"
    end
    shares = [(brm_level_share_index(level, values[f.codes], G), joint === nothing ?
               brm_level_share_weights(level, design, values[f.codes], G) :
               brm_level_joint_share_weights(level, joint, t.joint.m, values[f.codes], G))
              for f in t.population.factors]
    worst, at = 0.0, 0
    for (g, id) in enumerate(t.ids)
        c = rows.cells[id]
        expected = Dict{Int,Float64}()
        c.location.coefficient == 0 || (expected[c.location.coefficient] = 1.0)
        for term in c.location.terms
            expected[term.coordinate] = get(expected, term.coordinate, 0.0) + term.weight
        end
        computed = Dict{Int,Float64}()
        for (j, v) in t.covered
            if v.kind === :component
                computed[j] = W[v.k][g, v.j]
            else
                index, weights = shares[v.k]
                computed[j] = sum((weights[g, m] for m in axes(index, 2)
                                   if index[g, m] == v.code); init=0.0)
            end
        end
        for j in union(keys(expected), keys(computed))
            a, e = get(computed, j, 0.0), get(expected, j, 0.0)
            d = abs(a - e) / max(1.0, abs(e))
            d > worst && ((worst, at) = (d, g))
        end
    end
    worst <= 1e-9 && return nothing
    "the location weights its program data give differ from the row map at level " *
        "`$(rows.cells[t.ids[at]].level)` by $(worst) (relative)"
end

# ---- HSGP basis-weight blocks ------------------------------------------------

# An HSGP term's basis-weight blocks as one chart cell over its standardized
# weights: an ungrouped term's `<term>.beta_raw`, one per basis function, or a
# grouped `by = g` term's `<term>.<weights>`, levels × basis functions, whose
# rows come as one basis block per level. Weight `b` of level `g` has prior
# `N(0, 1)` and maps to `s[b] * z[g, b]`, `s` the term's spectral scales. A
# grouped term with basis blocks shares one `sd` and length scale over its
# levels, hence `s` (a term whose levels are correlated or scaled per level has
# level cells instead, `adaptive_centering_cells`): the cell's location is 0
# and its log scale `log s[b]` in every level.
function _rk_centering_hsgp(cx::_RKCenteringContext, rows, b, ids)
    i = findfirst(r -> r.kind === :hsgp && r.declaration === b.term, cx.records)
    i === nothing && return "no HSGP record names the term"
    record = cx.records[i]
    latent = record.grouped ? Symbol(b.term, ".", record.locals.weights) :
        Symbol(b.term, ".beta_raw")
    # The latent's packed order: levels within each basis function (column-major).
    ids = sort(ids; by=i -> rows.cells[i].effect)
    cells = rows.cells[ids]
    _rk_centering_whole(cx, latent, [c.effect for c in cells]) ||
        return _RK_CENTERING_NOT_WHOLE
    record.spectral isa Symbol || return "no program value holds its spectral scales"
    all(c -> c.target == first(b.target), cells) || return "its basis functions have " *
        "different compiled frames"
    basis = record.fit isa Pair ? first(record.fit) : record.fit
    G = record.grouped ? length(record.levels) : 1
    table = nothing
    if record.grouped
        length(cells) == G * b.n_basis &&
            all(c.term == (k - 1) ÷ G + 1 && c.level_index == mod1(k, G)
                for (k, c) in enumerate(cells)) ||
            return "its cells are not the latent's levels × basis functions in packed order"
        # As for a random-effect block, the fitted level set is the first argument.
        table = _rk_centering_level_table(cx, b.term)
        table === nothing && return "its levels are not read from a fitted level table"
    end
    (; kind=:hsgp, b, ids, latent, record, basis, table, n_levels=G,
       plate=nothing, local_term=nothing, sub=nothing, term=b.term,
       spectral=Symbol(b.term, ".", record.spectral))
end

# ---- Record-member plate blocks ----------------------------------------------

# Split `<plate>.<member_index>.<local_name>` for a record component's block.
function _rk_centering_plate_part(name::Symbol, plates::Set{Symbol})
    parts = split(String(name), '.'; limit=3)
    length(parts) == 3 || return nothing
    plate = Symbol(parts[1])
    plate in plates && !isempty(parts[2]) && all(isdigit, parts[2]) || return nothing
    (; plate, index=parse(Int, parts[2]), local_name=Symbol(parts[3]))
end

# Parse a `:cell_component` plate's submodel definition and call arguments from
# the retained program so member-local blocks share the bridge's analysis and
# emit `plate[ivar].<local> = ...` definitions via RKPPL's `Base.merge`.
function _rk_centering_plate_submodel(emitted, r)
    plate = r.declaration
    ivar, callee, actuals = nothing, nothing, nothing
    for raw in emitted.main.args
        s = _brm_undoc(raw)
        Meta.isexpr(s, :macrocall) && s.args[1] === Symbol("@plate") || continue
        loop = last(s.args)
        Meta.isexpr(loop, :for, 2) && Meta.isexpr(loop.args[1], :(=), 2) &&
            loop.args[1].args[1] isa Symbol && Meta.isexpr(loop.args[2], :block) || continue
        cand_ivar = loop.args[1].args[1]
        for st_raw in loop.args[2].args
            st = _brm_undoc(st_raw)
            Meta.isexpr(st, :call, 3) && st.args[1] === :~ &&
                Meta.isexpr(st.args[2], :ref, 2) && st.args[2].args[1] === plate &&
                st.args[2].args[2] === cand_ivar && Meta.isexpr(st.args[3], :call) &&
                st.args[3].args[1] isa Symbol || continue
            ivar = cand_ivar
            callee = st.args[3].args[1]
            actuals = collect(Any, st.args[3].args[2:end])
            break
        end
        ivar === nothing || break
    end
    callee === nothing && return nothing
    sig, body = nothing, nothing
    for raw in emitted.defs
        def = _brm_undoc(raw)
        if Meta.isexpr(def, :macrocall)
            vals = filter(a -> !(a isa LineNumberNode), def.args[2:end])
            length(vals) == 1 || continue
            def = only(vals)
        end
        def isa Expr && def.head in (:(=), :function) && length(def.args) == 2 &&
            Meta.isexpr(def.args[1], :call) && def.args[1].args[1] === callee || continue
        sig, body = def.args[1], def.args[2]
        break
    end
    sig === nothing && return nothing
    formals = Symbol[Meta.isexpr(a, :(::)) ? a.args[1] : a for a in sig.args[2:end]]
    length(formals) == length(actuals) || return nothing
    param_map = Dict{Symbol,Any}(f => a for (f, a) in zip(formals, actuals))
    param_outer = Dict{Symbol,Tuple{Symbol,Bool}}()
    for (f, a) in param_map
        if Meta.isexpr(a, :ref, 2) && a.args[1] isa Symbol && a.args[2] === ivar
            param_outer[f] = (a.args[1], true)
        elseif a isa Symbol
            param_outer[f] = (a, false)
        end
    end
    body_args = Meta.isexpr(body, :block) ? body.args : Any[body]
    statements = Any[_brm_undoc(s) for s in body_args if !(s isa LineNumberNode)]
    assignments = Dict{Symbol,Any}()
    calls = Dict{Symbol,Expr}()
    locals = Set{Symbol}()
    for s in statements
        if Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol
            assignments[s.args[1]] = s.args[2]
            push!(locals, s.args[1])
        elseif Meta.isexpr(s, :call, 3) && s.args[1] in (:~, :.~)
            lhs = s.args[2]
            root = lhs isa Symbol ? lhs :
                Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol ? lhs.args[1] : nothing
            root === nothing || push!(locals, root)
            s.args[1] === :~ && lhs isa Symbol && Meta.isexpr(s.args[3], :call) &&
                (calls[lhs] = s.args[3])
        end
    end
    taken = _rk_source_symbols!(Set{Symbol}(), body_args)
    union!(taken, formals)
    level_tables = Dict{Symbol,Symbol}(t.block => t.level_set for t in r.member_levels)
    # The shared program's declarations include adaptive-only R2D2 blocks,
    # which the coordinate transport's r.members deliberately omits.
    records = first(r.member_adaptive).coordinates
    hsgps = Dict{Symbol,Any}(m.declaration => m for m in records if m.kind === :hsgp)
    ranefs = Dict{Symbol,Any}(_rk_adaptive_binding(m) => m
        for m in records if m.kind in (:ranef, :r2d2_ranef))
    (; plate, records, r.member_fits, ivar, formals, param_map, param_outer, statements, assignments,
       calls, locals, taken, level_tables, hsgps, ranefs,
       n_members=length(r.member_adaptive))
end

# Record components indexed by plate declaration.
function _rk_centering_plate_info(cx::_RKCenteringContext)
    emitted = _rk_retained_program(cx.rk)
    info = Dict{Symbol,NamedTuple}()
    for r in cx.records
        r.kind === :cell_component && !isempty(r.member_adaptive) || continue
        sub = _rk_centering_plate_submodel(emitted, r)
        sub === nothing || (info[r.declaration] = sub)
    end
    info
end

# A fresh local name inside a component submodel, avoiding both its existing
# locals and its formal arguments (which RKPPL forbids shadowing in `merge`).
function _rk_centering_member_name!(sub, base)
    name = Symbol(base)
    k = 1
    while name in sub.taken
        k += 1
        name = Symbol(base, "_", k)
    end
    push!(sub.taken, name)
    push!(sub.locals, name)
    name
end

_rk_centering_subst_symbol(ex, old::Symbol, new::Symbol) =
    ex === old ? new :
    ex isa Expr ? Expr(ex.head, (_rk_centering_subst_symbol(a, old, new) for a in ex.args)...) :
    ex

# Rewrite an expression written in a component submodel's local vocabulary into
# one valid inside `plate[idx].<local> = ...`: formal parameters map to their
# call actuals at `idx`, component locals map to `plate[idx].<local>`, and
# top-level names/callables stay as-is.
function _rk_centering_plate_expr(sub, idx::Symbol, ex)
    if ex isa Symbol
        haskey(sub.param_map, ex) && return _rk_centering_subst_symbol(sub.param_map[ex], sub.ivar, idx)
        ex in sub.locals && return Expr(:., Expr(:ref, sub.plate, idx), QuoteNode(ex))
        return ex
    elseif !(ex isa Expr)
        return ex
    elseif Meta.isexpr(ex, :., 2)
        return ex.args[2] isa QuoteNode ?
            Expr(:., _rk_centering_plate_expr(sub, idx, ex.args[1]), ex.args[2]) :
            Expr(:., ex.args[1], _rk_centering_plate_expr(sub, idx, ex.args[2]))
    elseif Meta.isexpr(ex, :kw, 2)
        return Expr(:kw, ex.args[1], _rk_centering_plate_expr(sub, idx, ex.args[2]))
    elseif Meta.isexpr(ex, :call)
        return Expr(:call, ex.args[1], (_rk_centering_plate_expr(sub, idx, a) for a in ex.args[2:end])...)
    end
    Expr(ex.head, (_rk_centering_plate_expr(sub, idx, a) for a in ex.args)...)
end

# Program expression (in component-local vocabulary, or top-level for a shared
# parameter) holding coordinate `i` of member `m`. `nothing` if `i` belongs to
# another member or has no layout entry.
function _rk_centering_member_coordinate(cx::_RKCenteringContext, sub, m::Int, i::Int)
    prefix = string(sub.plate, ".")
    for (name, e) in cx.entries
        e.offset <= i < e.offset + e.size || continue
        sname = String(name)
        if !startswith(sname, prefix)
            expr = cx.names[i] == sname ? _rk_centering_path(name) :
                Expr(:ref, _rk_centering_path(name), i - e.offset + 1)
            return (; entry=name, local_entry=nothing, expr, e.transform)
        end
        local_name = Symbol(sname[ncodeunits(prefix)+1:end])
        cname = cx.names[i]
        startswith(cname, sname) || return nothing
        member_tag = string(".", m)
        suffix = cname[ncodeunits(sname)+1:end]
        if suffix == member_tag
            return (; entry=name, local_entry=local_name,
                      expr=_rk_centering_path(local_name), e.transform)
        elseif startswith(suffix, string(member_tag, "."))
            rest = suffix[ncodeunits(member_tag)+2:end]
            idxs = parse.(Int, split(rest, '.'))
            return (; entry=name, local_entry=local_name,
                      expr=Expr(:ref, _rk_centering_path(local_name), idxs...), e.transform)
        end
        return nothing
    end
    nothing
end

function _rk_centering_member_log_scale(cx::_RKCenteringContext, sub, m::Int, ls)
    parts = Any[]
    ls.constant == 0 || push!(parts, Float64(ls.constant))
    for a in Iterators.flatten((ls.linear, ls.bounded))
        v = _rk_centering_member_coordinate(cx, sub, m, a.coordinate)
        v !== nothing && v.transform in _RK_CENTERING_POSITIVE ||
            return "its scale coordinate does not name a positive program value"
        push!(parts, _rk_centering_weighted(a.weight, Expr(:call, :log, v.expr)))
    end
    for a in ls.unit
        v = _rk_centering_member_coordinate(cx, sub, m, a.coordinate)
        v !== nothing && v.transform in (:logistic, :interval) ||
            return "its scale reads a coordinate that is not a unit-interval program value"
        a.log_weight == 0 ||
            push!(parts, _rk_centering_weighted(a.log_weight, Expr(:call, :log, v.expr)))
        a.log1m_weight == 0 || push!(parts, _rk_centering_weighted(a.log1m_weight,
            Expr(:call, :log1p, Expr(:call, :-, v.expr))))
    end
    for a in ls.simplex
        v = _rk_centering_member_coordinate(cx, sub, m, first(a.coordinates))
        v === nothing && return "its scale reads a simplex the layout does not name"
        e = cx.entries[v.entry]
        if v.local_entry === nothing
            e.transform === :simplex && a.coordinates == collect(e.offset:(e.offset + e.size - 1)) ||
                return "its scale reads a share that is not one whole simplex program value"
            push!(parts, _rk_centering_weighted(a.weight, Expr(:call, :log,
                Expr(:ref, _rk_centering_path(v.entry), a.entry))))
        else
            n = length(a.coordinates)
            e.transform === :simplex && e.size == sub.n_members * n &&
                a.coordinates == collect((e.offset + (m - 1) * n):(e.offset + m * n - 1)) ||
                return "its scale reads a share that is not one whole simplex program value"
            push!(parts, _rk_centering_weighted(a.weight, Expr(:call, :log,
                Expr(:ref, _rk_centering_path(v.local_entry), a.entry))))
        end
    end
    isempty(parts) ? 0.0 : length(parts) == 1 ? only(parts) : Expr(:call, :+, parts...)
end

function _rk_centering_member_matched(cx::_RKCenteringContext, sub, m::Int, margin, i::Int)
    for r in sub.records
        r.kind === :population && r.predictor === margin.predictor &&
            r.coefficient === margin.coefficient || continue
        index = get(r, :index, ())
        entry_name = Symbol(sub.plate, ".", r.declaration)
        name = isempty(index) ? string(entry_name, ".", m) :
            string(entry_name, ".", m, ".", join(index, "."))
        name == cx.names[i] && haskey(cx.entries, entry_name) &&
            cx.entries[entry_name].transform === :identity || continue
        path = _rk_centering_path(r.declaration)
        return isempty(index) ? path : Expr(:ref, path, index...)
    end
    return "its matched coefficient `$(cx.names[i])` is not an unbounded population value"
end

# The length `n` a component's program declares a coefficient block with
# (`D[1:n] .~ law`): a program value or a number. `nothing` without one.
function _rk_centering_block_length(sub, declaration::Symbol)
    for s in sub.statements
        Meta.isexpr(s, :call, 3) && s.args[1] === :.~ &&
            Meta.isexpr(s.args[2], :ref, 2) && s.args[2].args[1] === declaration || continue
        range = s.args[2].args[2]
        Meta.isexpr(range, :call, 3) && range.args[1] === :(:) && range.args[2] == 1 &&
            (range.args[3] isa Union{Symbol,Integer}) && return range.args[3]
    end
    nothing
end

function _rk_centering_member_component_coordinates(cx::_RKCenteringContext, sub, m::Int, c)
    if c.split !== nothing
        coords = Int[]
        for j in c.slots
            entry_name = Symbol(sub.plate, ".", c.split[j])
            e = get(cx.entries, entry_name, nothing)
            e !== nothing && e.size == sub.n_members ||
                return "population coefficient `$(entry_name)` is not one scalar per member"
            i = e.offset + m - 1
            cx.names[i] == "$(entry_name).$m" ||
                return "population coefficient `$(entry_name)` is not packed in member order"
            push!(coords, i)
        end
        return coords
    end
    entry_name = Symbol(sub.plate, ".", c.declaration)
    haskey(cx.entries, entry_name) || return "population coefficients `$(entry_name)` have no layout entry"
    e = cx.entries[entry_name]
    # As at the top level, only the recorded `c.slots` of the member's
    # `ncoef` design columns (all of them unless an `r2d2` budget sets the
    # others' priors).
    if c.column === nothing
        e.size == sub.n_members * c.ncoef || return "population coefficients `$(entry_name)` have " *
            "$(e.size) coordinates for $(sub.n_members) members of $(c.ncoef) design columns"
        base = e.offset + (m - 1) * c.ncoef
        coords = [base + j - 1 for j in c.slots]
        ok = (c.ncoef == 1 && cx.names[base] == "$(entry_name).$m") ||
            all(cx.names[i] == "$(entry_name).$m.$j" for (j, i) in zip(c.slots, coords))
        ok || return "population coefficients `$(entry_name)` are not packed in member order"
        return coords
    end
    t = c.column
    e.size % (sub.n_members * c.ncoef) == 0 || return "joint population coefficients `$(entry_name)` " *
        "are not packed coefficients × predictors per member"
    ntargets = e.size ÷ (sub.n_members * c.ncoef)
    t <= ntargets || return "joint population coefficients `$(entry_name)` have no column $t"
    base = e.offset + (m - 1) * (c.ncoef * ntargets) + (t - 1) * c.ncoef
    coords = [base + j - 1 for j in c.slots]
    all(cx.names[i] == "$(entry_name).$m.$j.$t" for (j, i) in zip(c.slots, coords)) ||
        return "joint population coefficients `$(entry_name)` are not packed " *
            "coefficients × predictors as their records name them"
    coords
end

# An HSGP term (ungrouped or grouped `by = g`) inside a record component
# (`curves[e.id] ~ trend(e)`): one chart cell over the plate's packed weights
# `<plate>.<term>.beta_raw` (vector per member) or `<plate>.<term>.<weights>`
# (levels × basis functions matrix per member) in plate-then-column order
# (RKPPL 0.1.408 / 0.1.411+).
function _rk_centering_member_hsgp(cx::_RKCenteringContext, rows, b, ids,
                                   sub, local_term::Symbol, plates::Set{Symbol})
    haskey(sub.hsgps, local_term) || return "no HSGP record names the member term"
    record = sub.hsgps[local_term]
    plate = sub.plate
    scoped_term = Symbol(plate, ".", local_term)
    latent = record.grouped ? Symbol(scoped_term, ".", record.locals.weights) :
        Symbol(scoped_term, ".beta_raw")
    ids = sort(ids; by=i -> rows.cells[i].effect)
    cells = rows.cells[ids]
    _rk_centering_whole(cx, latent, [c.effect for c in cells]) ||
        return _RK_CENTERING_NOT_WHOLE
    record.spectral isa Symbol || return "no program value holds its spectral scales"
    all(c -> c.target == first(b.target), cells) || return "its basis functions have " *
        "different compiled frames"
    raw_basis = record.fit isa Pair ? first(record.fit) : record.fit
    basis = raw_basis === nothing ? nothing : get(sub.member_fits, raw_basis, raw_basis)
    table = nothing
    member_n_levels = 1
    if record.grouped
        table = get(sub.level_tables, local_term, nothing)
        table === nothing && return "its levels are not read from a fitted level table"
        by_member = [Int[] for _ in 1:sub.n_members]
        for id in ids
            part = _rk_centering_plate_part(rows.blocks[rows.cells[id].block].term, plates)
            part !== nothing && 1 <= part.index <= sub.n_members ||
                return "its cells are not indexed by member in plate order"
            push!(by_member[part.index], id)
        end
        reduce(vcat, by_member; init=Int[]) == ids ||
            return "its cells are not packed in plate order"
        member_n_levels = zeros(Int, sub.n_members)
        for m in 1:sub.n_members
            m_ids = by_member[m]
            isempty(m_ids) && continue
            m_cells = rows.cells[m_ids]
            G_m = maximum(c.level_index for c in m_cells)
            n_basis_m = rows.blocks[first(m_cells).block].n_basis
            length(m_cells) == G_m * n_basis_m &&
                all(c.term == (pos - 1) ÷ G_m + 1 && c.level_index == mod1(pos, G_m)
                    for (pos, c) in enumerate(m_cells)) ||
                return "its member cells are not levels × basis functions in packed order"
            member_n_levels[m] = G_m
        end
    end
    (; kind=:hsgp, b, ids, latent, record, basis, table, n_levels=member_n_levels,
       plate, local_term, sub, term=scoped_term,
       spectral=Symbol(scoped_term, ".", record.spectral))
end

# A random-effect block inside a record component (`curves[e.id] ~ shift(e)`):
# one chart cell over the plate's packed matrix `<plate>.<z>` (levels × terms
# per member, in plate-then-column order; RKPPL 0.1.411+). Every non-empty
# member must agree on the symbolic scale, correlation and location expressions;
# per-member level counts and population projection weights are verified against
# `adaptive_centering_cells` for every member.
function _rk_centering_member_ranef(cx::_RKCenteringContext, rows, sub,
                                    local_binding::Symbol, ids, plates::Set{Symbol}; cross_terms)
    haskey(sub.ranefs, local_binding) || return "its random-effect record is not an ordinary " *
        "or R2D2-scaled block"
    record = sub.ranefs[local_binding]
    plate = sub.plate
    latent = Symbol(plate, ".", record.z)
    ids = sort(ids; by=i -> rows.cells[i].effect)
    cells = rows.cells[ids]
    _rk_centering_whole(cx, latent, [c.effect for c in cells]) ||
        return _RK_CENTERING_NOT_WHOLE
    any(c -> !isempty(c.location.containers), cells) && return "centred on the cells " *
        "of a containing grouping (nested cells)"
    any(c -> !isempty(c.location.walks), cells) && return "centred on rw walk cells " *
        "(nested cells)"
    any(c -> any(t -> t.log_scale != 0, c.location.terms), cells) && return "centred " *
        "on a sum-to-zero rw walk's path, scaled by the walk's SD"
    K = length(record.margins)
    by_member = [Int[] for _ in 1:sub.n_members]
    member_blocks = Vector{Any}(fill(nothing, sub.n_members))
    for id in ids
        c = rows.cells[id]
        b = rows.blocks[c.block]
        part = _rk_centering_plate_part(b.binding, plates)
        part !== nothing && 1 <= part.index <= sub.n_members ||
            return "its cells are not indexed by member in plate order"
        m = part.index
        push!(by_member[m], id)
        if member_blocks[m] === nothing
            member_blocks[m] = b
        elseif member_blocks[m].block != b.block
            return "its member has multiple random-effect blocks for one latent"
        end
    end
    reduce(vcat, by_member; init=Int[]) == ids ||
        return "its cells are not packed in plate order"
    active = [m for m in 1:sub.n_members if member_blocks[m] !== nothing]
    isempty(active) && return _RK_CENTERING_NOT_WHOLE
    ref_b = member_blocks[first(active)]
    all(m -> member_blocks[m].target == ref_b.target, active) ||
        return "its members have different compiled frames"
    member_n_levels = zeros(Int, sub.n_members)
    for m in active
        b_m = member_blocks[m]
        G_m = b_m.n_levels
        m_cells = rows.cells[by_member[m]]
        b_m.n_terms == K && length(m_cells) == G_m * K &&
            all(c.term == (pos - 1) ÷ G_m + 1 && c.level_index == mod1(pos, G_m)
                for (pos, c) in enumerate(m_cells)) ||
            return "its member cells are not the latent's levels × terms in packed order"
        member_n_levels[m] = G_m
    end
    log_scale = Any[]
    for k in 1:K
        first_ls = nothing
        for m in active
            ls = _rk_centering_member_log_scale(cx, sub, m, member_blocks[m].log_scales[k])
            ls isa AbstractString && return ls
            if first_ls === nothing
                first_ls = ls
            elseif first_ls != ls
                return "its members have different scale expressions"
            end
        end
        push!(log_scale, first_ls)
    end
    log_diagonal = Any[0.0 for _ in 1:K]
    if K > 1
        if all(m -> !isempty(member_blocks[m].correlation.free), active)
            L = get(record, :L, nothing)
            e = L === nothing ? nothing : get(cx.entries, Symbol(plate, ".", L), nothing)
            nfree = K * (K - 1) ÷ 2
            e !== nothing && e.size == sub.n_members * nfree &&
                all(m -> member_blocks[m].correlation.free ==
                    collect((e.offset + (m - 1) * nfree):(e.offset + m * nfree - 1)), active) ||
                return "its correlation factor is neither the program's sampled `L` " *
                    "nor a known correlation the rows state"
            for k in 2:K
                log_diagonal[k] = Expr(:call, :log, Expr(:ref, _rk_centering_path(L), k, k))
            end
        elseif all(m -> isempty(member_blocks[m].correlation.free) &&
                length(member_blocks[m].correlation.cpc) == K * (K - 1) ÷ 2, active)
            first_diag = nothing
            for m in active
                cpc = member_blocks[m].correlation.cpc
                # Opposite signs give the same diagonal but different shifts.
                cross_terms && cpc != ref_b.correlation.cpc &&
                    return "its members have different known correlations for the cross terms"
                diag_m = Any[0.0 for _ in 1:K]
                for k in 2:K
                    first_idx = (k - 1) * (k - 2) ÷ 2
                    diag_m[k] = sum(log1p(-cpc[first_idx + j]^2) for j in 1:(k - 1)) / 2
                end
                if first_diag === nothing
                    first_diag = diag_m
                elseif first_diag != diag_m
                    return "its members have different known correlations"
                end
            end
            log_diagonal = first_diag
        else
            return "its correlation factor is neither the program's sampled `L` " *
                "nor a known correlation the rows state"
        end
    end
    mixing = nothing
    if any(m -> !isempty(member_blocks[m].mixing), active)
        mixing = get(record, :mixing, nothing)
        e = mixing === nothing ? nothing : get(cx.entries, Symbol(plate, ".", mixing), nothing)
        all_mixing = reduce(vcat, (member_blocks[m].mixing for m in active); init=Int[])
        e !== nothing && e.transform === :exp &&
            all_mixing == collect(e.offset:(e.offset + e.size - 1)) ||
            return "its Student-t mixing weights are not one program value `w` " *
                "sampled as `exp` of the rows' coordinates"
    end
    table = get(sub.level_tables, local_binding, nothing)
    local_table = nothing
    if table !== nothing
        call = get(sub.calls, local_binding, nothing)
        if call !== nothing && length(call.args) >= 2 && call.args[2] isa Symbol &&
                get(sub.param_outer, call.args[2], nothing) == (table, true)
            local_table = call.args[2]
        else
            table = nothing
        end
    end
    # A plate matrix's named log-scale endpoint must match each member's shape
    # (G_i × K), even for K = 1; only a constant literal avoids sizing by table.
    (K > 1 || mixing !== nothing || !(only(log_scale) isa Real)) && table === nothing &&
        return "its levels are not read from a fitted level table"
    function is_data_col(col)
        col === nothing && return true
        source = _rk_centering_multiplier_source(col)
        haskey(sub.param_outer, source) &&
            haskey(cx.rk.plan.columns, first(sub.param_outer[source]))
    end
    terms = NamedTuple[]
    for k in 1:K
        m_ids_k = Dict{Int,Vector{Int}}()
        reads_k = Dict{Int,Set{Int}}()
        for m in active
            G_m = member_n_levels[m]
            slice = by_member[m][((k - 1) * G_m + 1):(k * G_m)]
            m_ids_k[m] = slice
            reads_k[m] = Set{Int}(j for id in slice
                for c in (rows.cells[id],)
                for j in Iterators.flatten(((c.location.coefficient,),
                    (t.coordinate for t in c.location.terms))) if j != 0)
        end
        read = _rk_centering_ranef_read_in(sub.assignments, local_binding, k)
        if all(m -> isempty(reads_k[m]), active)
            push!(terms, (; k, read, population=nothing, joint=nothing, matched=nothing,
                member_ids=m_ids_k, member_covered=nothing))
            continue
        end
        read === nothing && return "the program reads the block in a form the bridge " *
            "does not parse (not `b[level, $k]` or `b[level, $k] .* column`)"
        table === nothing && return "its levels are not read from a fitted level table"
        margin = rows.cells[first(m_ids_k[first(active)])].margin
        margin === nothing && return "its cells name no margin whose population the location reads"
        predictor = margin.predictor
        # A member's joined `|ID|` block is centred as the native rows centre
        # it (`_rk_centering_joined_matched`): each member's cells on its
        # matched coefficient alone, read as for a model-valued slope below.
        joined = haskey(record, :joint_columns) &&
            all(m -> _rk_centering_matched_alone(rows.cells[m_ids_k[m]]) != 0, active)
        joint = joined ? nothing : _rk_centering_joint_design_in(sub.assignments,
            sub.records, local_binding, record.group, k, predictor, read)
        joint isa AbstractString && return joint
        columns = joint === nothing ? (read.column,) : joint.columns
        if joined || any(c -> !is_data_col(c), columns)
            first_matched = nothing
            for m in active
                m_cells_k = rows.cells[m_ids_k[m]]
                i_m = first(m_cells_k).location.coefficient
                i_m != 0 && all(c -> c.location.coefficient == i_m && isempty(c.location.terms),
                                m_cells_k) ||
                    return "its location projects other terms onto a model-valued random-effect " *
                        "column on `$predictor`, which has no data-only design"
                matched = _rk_centering_member_matched(cx, sub, m, margin, i_m)
                matched isa AbstractString && return matched
                if first_matched === nothing
                    first_matched = matched
                elseif first_matched != matched
                    return "its members match different population coefficients"
                end
            end
            push!(terms, (; k, read, population=nothing, joint=nothing, matched=first_matched,
                member_ids=m_ids_k, member_covered=nothing))
            continue
        end
        population = _rk_centering_population_in(sub.assignments, sub.calls, sub.records,
            cx.entries, read.name; entry_name=s -> Symbol(plate, ".", s), members=sub.n_members)
        population isa AbstractString && return population
        population === nothing && return "the program's population summands are not in " *
            "a form the bridge reads"
        for f in population.factors
            _rk_centering_block_length(sub, f.declaration) === nothing && return "the " *
                "program declares the factor coefficients `$(f.declaration)` without a length"
        end
        member_covered = Dict{Int,Dict{Int,Any}}()
        for m in active
            covered_m = Dict{Int,Any}()
            for (ci, c) in enumerate(population.components)
                coords = _rk_centering_member_component_coordinates(cx, sub, m, c)
                coords isa AbstractString && return coords
                for (j, x) in zip(c.slots, coords)
                    transform = cx.entries[Symbol(plate, ".",
                        c.split === nothing ? c.declaration : c.split[j])].transform
                    covered_m[x] = (; kind=:component, k=ci, j, transform)
                end
            end
            for (fi, f) in enumerate(population.factors)
                entry_name = Symbol(plate, ".", f.declaration)
                haskey(cx.entries, entry_name) ||
                    return "population factor `$(entry_name)` has no layout entry"
                e = cx.entries[entry_name]
                fprefix = "$(entry_name).$m."
                for idx in e.offset:(e.offset + e.size - 1)
                    startswith(cx.names[idx], fprefix) || continue
                    l = parse(Int, cx.names[idx][ncodeunits(fprefix)+1:end])
                    covered_m[idx] = (; kind=:factor, k=fi, code=l + f.offset, e.transform)
                end
            end
            for j in sort!(collect(reads_k[m]))
                haskey(covered_m, j) || return "its location reads `$(cx.names[j])`, which is " *
                    "not a population coefficient the bridge expresses"
            end
            for (_, c) in covered_m
                c.transform === :identity || return "the population coefficient " *
                    "its location would read is not an unbounded coordinate"
            end
            member_covered[m] = covered_m
        end
        fixed = unique(_rk_centering_fixed_columns(rows, rows.cells[m_ids_k[m]], member_covered[m])
                       for m in active)
        length(fixed) == 1 || return "its members match different population coefficients"
        push!(terms, (; k, read, population, joint, matched=nothing,
            member_ids=m_ids_k, member_covered, fixed=only(fixed)))
    end
    level_indices = _rk_centering_level_indices(terms)
    (; kind=:ranef, b=ref_b, ids, latent, record, log_scale, log_diagonal, mixing,
       table, local_table, terms, level_index=_rk_centering_common_level(level_indices),
       level_indices, plate, sub, member_n_levels, active, n_terms=K, featured=())
end

function _rk_centering_member_ranef_definitions!(cx::_RKCenteringContext, p, key)
    sub = p.sub
    defs = Any[]
    define!(base, rhs, doc) = _rk_centering_ranef_define!(defs, cx, p, key, base, rhs, doc)
    K = p.n_terms
    n_levels = p.local_table === nothing ? nothing : Expr(:call, :length, p.local_table)
    # Keep level-table reads (`fit_levels`, a string vector) strictly in
    # data-only definitions so host `prepare_data` computes the per-member
    # zero matrix/vector shape (unpacked 3D padded `(N, max_G, K)` in JAX) and
    # string arrays never enter JAX device code.
    level_zeros_sym = Ref{Union{Nothing,Symbol}}(nothing)
    level_zeros!() = begin
        level_zeros_sym[] === nothing && (level_zeros_sym[] = define!("centering_level_zeros",
            Expr(:call, :zeros, n_levels),
            "Per-member zero vector sized to `$(p.table)` (data-only), for shaping " *
            "`$(p.latent)`'s cell endpoints."))
        level_zeros_sym[]
    end
    level_mat_zeros_sym = Ref{Union{Nothing,Symbol}}(nothing)
    level_mat_zeros!() = begin
        level_mat_zeros_sym[] === nothing && (level_mat_zeros_sym[] = define!("centering_level_matrix_zeros",
            Expr(:call, :zeros, n_levels, K),
            "Per-member zero matrix sized to `$(p.table)` × $K (data-only), for shaping " *
            "`$(p.latent)`'s cell endpoints."))
        level_mat_zeros_sym[]
    end
    log_scale = if K == 1 && p.mixing === nothing && only(p.log_scale) isa Real
        Float64(only(p.log_scale))
    elseif K == 1 && p.mixing === nothing
        local_ls = define!("centering_log_scale",
            Expr(:call, :.+, level_mat_zeros!(), only(p.log_scale)),
            "The per-member log scales of `$(p.latent)`'s adaptive-centring cells, " *
            "levels × 1: the log of the block's scale.")
        Symbol(sub.plate, ".", local_ls)
    elseif K == 1
        local_ls = define!("centering_log_scale",
            Expr(:call, :.+, level_mat_zeros!(),
                Expr(:call, :.+,
                    Expr(:call, :.*, 0.5, Expr(:., :log, Expr(:tuple, _rk_centering_path(p.mixing)))),
                    only(p.log_scale))),
            "The per-member log scales of `$(p.latent)`'s adaptive-centring cells, " *
            "levels × 1: the log of the block's scale, and per level half the log of " *
            "its Student-t mixing weight.")
        Symbol(sub.plate, ".", local_ls)
    else
        per_term = [d == 0 ? s : Expr(:call, :+, s, d)
                    for (s, d) in zip(p.log_scale, p.log_diagonal)]
        by_level = p.mixing === nothing ? level_mat_zeros!() :
            Expr(:call, :.+, level_mat_zeros!(),
                Expr(:call, :.*, 0.5, Expr(:., :log, Expr(:tuple, _rk_centering_path(p.mixing)))))
        local_ls = define!("centering_log_scale", Expr(:call, :.+,
                by_level,
                Expr(:call, :transpose, Expr(:vect, per_term...))),
            "The per-member log scales of `$(p.latent)`'s adaptive-centring cells, " *
            "levels × terms: per term the log of its scale and of its correlation " *
            "factor's diagonal entry" * (p.mixing === nothing ? "" :
            ", and per level half the log of its Student-t mixing weight") * ".")
        Symbol(sub.plate, ".", local_ls)
    end
    columns = Any[]
    for t in p.terms
        if t.population === nothing
            push!(columns, t.matched === nothing ? nothing :
                Expr(:call, :.+, level_zeros!(), t.matched))
            continue
        end
        level = t.read.level
        ones_column = Expr(:call, :ones, Expr(:call, :length, level))
        design_column(c) = c === nothing ? ones_column : _rk_centering_multiplier_expr(c)
        design = design_column(t.read.column)
        joint = t.joint === nothing ? nothing : define!("centering_design",
            Expr(:call, :hcat, map(design_column, t.joint.columns)...),
            "The per-member random-effect design of `$(p.b.group)` on the predictor " *
            "term $(t.k) of `$(p.latent)` enters (data-only): one column per random-effect term.")
        summands = Any[]
        for (i, c) in enumerate(t.population.components)
            population_design = _rk_centering_design_expr(c, level)
            described = c.design === nothing ? "the constant intercept column" :
                c.columns === nothing ? "`$(c.design)`'s columns" :
                "`$(c.design)`'s data columns (a model value's column is zero)"
            weights = define!("centering_weights", _rk_centering_fix_weights_expr(t, i,
                joint === nothing ?
                Expr(:call, :brm_level_projection, level, design, population_design, n_levels) :
                Expr(:call, :brm_level_joint_projection, level, joint, t.joint.m,
                     population_design, n_levels)),
                "Per-member least-squares weights of $described on each level's design " *
                "(data-only), the weights of `$(p.latent)`'s cell locations.")
            append!(summands, _rk_centering_component_summands(c, weights))
        end
        # Records can hold different numbers of codes per level, and `jax_source`
        # does not gather by an index table whose width differs by member. The
        # weights of every coefficient, times the coefficients, need no table.
        for f in t.population.factors
            indicators = define!("centering_indicators", Expr(:call, :brm_code_indicators,
                    f.codes, f.offset, _rk_centering_block_length(sub, f.declaration)),
                "Per-member indicator columns of `$(f.declaration)` (data-only).")
            weights = define!("centering_factor_weights", joint === nothing ?
                Expr(:call, :brm_level_projection, level, design, indicators, n_levels) :
                Expr(:call, :brm_level_joint_projection, level, joint, t.joint.m,
                     indicators, n_levels),
                "Per-member least-squares weights of those columns on each level's design (data-only).")
            push!(summands, Expr(:call, :*, weights, f.declaration))
        end
        push!(columns, length(summands) == 1 ? only(summands) : Expr(:call, :.+, summands...))
    end
    all(isnothing, columns) && return defs, 0.0, log_scale
    value = K == 1 ? Expr(:call, :.+, level_mat_zeros!(), only(columns)) :
        Expr(:call, :hcat, (c === nothing ? level_zeros!() : c
                            for c in columns)...)
    local_loc = define!("centering_location", value,
        "The per-member location of `$(p.latent)`'s adaptive-centring cells at each level" *
        (K > 1 ? ", one column per term" : "") * ".")
    defs, Symbol(sub.plate, ".", local_loc), log_scale
end

# Program port name holding a member-local data symbol (a formal parameter's
# outer vector/value, or a plate-scoped local).
_rk_centering_member_port(sub, sym::Symbol) =
    haskey(sub.param_outer, sym) ? first(sub.param_outer[sym]) : Symbol(sub.plate, ".", sym)

function _rk_centering_member_data_value(sub, sym::Symbol, values, m::Int)
    if haskey(sub.param_outer, sym)
        outer, sliced = sub.param_outer[sym]
        return sliced ? values[outer][m] : values[outer]
    end
    values[Symbol(sub.plate, ".", sym)][m]
end

function _rk_centering_check_member_weights(rows, p, values)
    sub = p.sub
    if p.table !== nothing && haskey(values, p.table)
        tables = values[p.table]
        length(tables) == sub.n_members || return "its program's level table holds " *
            "$(length(tables)) members for $(sub.n_members) record members"
        for m in 1:sub.n_members
            n_m = length(tables[m])
            n_m == p.member_n_levels[m] || return "member $m's level table holds $n_m " *
                "levels for $(p.member_n_levels[m]) cells"
        end
    end
    for t in p.terms
        t.population === nothing && continue
        syms = Symbol[t.read.level]
        append!(syms, _rk_centering_term_reads(t))
        foreach(c -> append!(syms, _rk_centering_design_reads(c)), t.population.components)
        append!(syms, (f.codes for f in t.population.factors))
        unique!(syms)
        for m in p.active
            G_m = p.member_n_levels[m]
            mvals = Dict{Symbol,Any}(s => _rk_centering_member_data_value(sub, s, values, m)
                for s in syms)
            mt = (; t..., ids=t.member_ids[m], covered=t.member_covered[m])
            why = _rk_centering_check_term_weights(rows, mt, mvals, G_m)
            why === nothing || return "member $m: $why"
        end
    end
    nothing
end

function _rk_centering_hsgp_definitions!(cx::_RKCenteringContext, p, key)
    if p.plate !== nothing
        idx = p.sub.ivar
        local_log = :brm_centering_log_scale_value
        lhs = Expr(:., Expr(:., Expr(:ref, p.plate, idx), QuoteNode(p.local_term)),
            QuoteNode(local_log))
        spec_expr = Expr(:., Expr(:., Expr(:ref, p.plate, idx), QuoteNode(p.local_term)),
            QuoteNode(p.record.spectral))
        log_scale = _rk_centering_hsgp_log_scales(spec_expr)
        doc = "The per-member log scale of `$(p.latent)`'s adaptive-centring cells: " *
            "the log of the spectral scales `$(p.spectral)`, floored smoothly at `exp(-150)`."
        if p.table !== nothing
            # The levels share one row of log scales. A product repeats it: its
            # result has sizes of its own in a JAX module, where a broadcast of
            # a column against a row whose lengths differ between members is
            # refused (ReactiveKernels 0.2.56). The product reads the logs of
            # the transposed scales: transposing the logs instead allocates in
            # the reverse sweep (160 B per member, ReactiveKernels 0.2.235).
            ones_local = _rk_centering_member_name!(p.sub, string("centering_level_ones_", key))
            ones_ref = Expr(:., Expr(:ref, p.plate, idx), QuoteNode(ones_local))
            ones_def = _rk_documented_definition(
                Expr(:(=), ones_ref, Expr(:call, :ones, Expr(:call, :length, Expr(:ref, p.table, idx)), 1)),
                _RKDefinitionDoc("Per-member column of ones, one per level of `$(p.table)` (data-only), " *
                    "for repeating `$(p.latent)`'s log scales in every level.",
                    LineNumberNode(0, Symbol("BayesianRegressionModels/src/rk_centering_cells.jl"))))
            log_scale = Expr(:call, :*, ones_ref,
                _rk_centering_hsgp_log_scales(Expr(:call, :transpose, spec_expr)))
            doc = "The per-member log scales of `$(p.latent)`'s adaptive-centring cells, " *
                "levels × basis functions: in every level of `$(p.table)` the log of the " *
                "spectral scales `$(p.spectral)` the levels share, floored smoothly at `exp(-150)`."
            def = _rk_documented_definition(Expr(:(=), lhs, log_scale),
                _RKDefinitionDoc(doc, LineNumberNode(0, Symbol("BayesianRegressionModels/src/rk_centering_cells.jl"))))
            return Any[ones_def, def], 0.0, Symbol(p.term, ".", local_log)
        end
        def = _rk_documented_definition(Expr(:(=), lhs, log_scale),
            _RKDefinitionDoc(doc, LineNumberNode(0, Symbol("BayesianRegressionModels/src/rk_centering_cells.jl"))))
        return Any[def], 0.0, Symbol(p.term, ".", local_log)
    end
    name = _rk_centering_name!(cx, string("centering_log_scale_", key))
    log_scale = _rk_centering_hsgp_log_scales(_rk_centering_path(p.spectral))
    doc = "The log scale of `$(p.latent)`'s adaptive-centring cells: the log of the " *
        "spectral scales `$(p.spectral)`, floored smoothly at `exp(-150)`."
    if p.table !== nothing
        # A grouped term's levels share the spectral scales: one row per level
        # of its level table, sized by the program's data. A `transpose` makes
        # the row, since a `reshape` of the logs allocates in the reverse sweep
        # (160 B, ReactiveKernels 0.2.235).
        log_scale = Expr(:call, :.+,
            Expr(:call, :reshape, Expr(:call, :zeros, Expr(:call, :length, p.table)), :(:), 1),
            Expr(:call, :transpose, log_scale))
        doc = "The log scales of `$(p.latent)`'s adaptive-centring cells, levels × basis " *
            "functions: in every level of `$(p.table)` the log of the spectral scales " *
            "`$(p.spectral)` the levels share, floored smoothly at `exp(-150)`."
    end
    def = _rk_documented_definition(Expr(:(=), name, log_scale),
        _RKDefinitionDoc(doc, LineNumberNode(0, Symbol("BayesianRegressionModels/src/rk_centering_cells.jl"))))
    Any[def], 0.0, name
end

# Check the program's level table against the coordinate record.
function _rk_centering_check_levels(p, values)
    p.table === nothing && return nothing
    if p.plate !== nothing
        tables = values[p.table]
        length(tables) == length(p.n_levels) || return "its program's level table holds " *
            "$(length(tables)) members for $(length(p.n_levels)) record members"
        for (m, expected) in enumerate(p.n_levels)
            n = length(tables[m])
            n == expected || return "member $m's level table holds $n levels for " *
                "$expected levels of cells"
        end
        return nothing
    end
    n = length(values[p.table])
    n == p.n_levels || return "its program's level table holds $n levels for " *
        "$(p.n_levels) levels of cells"
    nothing
end

# A covered random-effect block's design record. `column` is a one-term block's
# slope column; `columns`, `margins`, `mixing` and `correlation` describe every
# block, a correlated block's terms in order.
function _rk_centering_ranef_design(p, controls)
    columns = Tuple(t.read === nothing ? nothing :
        p.plate === nothing ? t.read.column :
        t.read.column === nothing ? nothing :
        _rk_centering_multiplier_map(c -> _rk_centering_member_port(p.sub, c),
            t.read.column) for t in p.terms)
    scoped(v) = v === nothing || p.plate === nothing ? v : Symbol(p.plate, ".", v)
    level_index = scoped(p.level_index)
    level_indices = map(scoped, p.level_indices)
    mixing = scoped(p.mixing)
    corr = p.n_terms > 1 && !isempty(p.b.correlation.free) ?
        get(p.record, :L, nothing) : nothing
    correlation = scoped(corr)
    common = (; family=:ranef, rows=controls, grouping=p.b.group, level_index,
        levels=p.table)
    rest = (; n_terms=p.n_terms, columns, level_indices,
        margins=Tuple(p.b.margins),
        mixing, correlation)
    p.n_terms == 1 ? merge(common, (; column=only(columns)), rest) : merge(common, rest)
end

# ---- The public call ---------------------------------------------------------

_rk_centering_key(latent::Symbol) = replace(String(latent), r"[^A-Za-z0-9_]" => "_")

# The native inventory describes exactly the wrapper's controls. A computed
# HSGP or walk scale has no native recipe, but the chart reads the fitted
# program's scale directly. Give these effects private planning positions
# after the native rows. Never expose those positions as controls.
# The native rows this bridge charts. Without `population`, coefficients keep
# their emitted frame and a random-effect cell's location reads them as the
# program's values.
function _rk_centering_rows(cx::_RKCenteringContext; hsgp, hsgp_levels, fields, population)
    (; rk, names) = cx
    chart_only = NamedTuple[]
    native = _adaptive_centering_cells(rk, names; hsgp, hsgp_levels, fields,
        cdar_coordinates=:innovations, chart_only, population)
    isempty(chart_only) && isempty(cx.walks) && return native
    assigned = [t.options for p in _rk_regression(rk.plan).predictors for t in p.terms
        if t.kind === :rw && !t.options.sum_to_zero &&
           _brm_is_derived_term_value(t.options.sigma_param)]
    isempty(chart_only) && isempty(assigned) && return native
    blocks, cells = Vector{NamedTuple}(native.blocks), Vector{NamedTuple}(native.cells)
    for (; binding, term, weights, reads) in chart_only
        n_basis = size(weights, 1)
        target = zeros(n_basis)
        for g in axes(weights, 2)
            block = length(blocks) + 1
            push!(blocks, (; block, family=:hsgp, kind=:basis, binding, term,
                level_index=g, n_basis, target, reads))
            for k in axes(weights, 1)
                effect = weights[k, g]
                push!(cells, (; cell=nothing, family=:hsgp, block, level_index=g,
                    term=k, effect, name=names[effect], target=0.0))
            end
        end
    end
    for o in assigned
        record = get(cx.walks, o.value, nothing)
        record === nothing && continue
        # A pruned walk has no entry. A single fitted step has no innovations.
        latent = Symbol(record.declaration, ".", record.locals.z)
        e = get(cx.entries, latent, nothing)
        (e === nothing || e.size == 0) && continue
        block = length(blocks) + 1
        reads = _brm_operation_references!(Set{Symbol}(), o.sigma_param)
        push!(blocks, (; block, family=:rw, binding=record.declaration, target=0.0, reads))
        for i in 1:e.size
            effect = e.offset + i - 1
            push!(cells, (; cell=nothing, family=:rw, block, level_index=i,
                term=1, effect, name=names[effect]))
        end
    end
    (; blocks, cells)
end

# Index each row once. A grouped HSGP term has a basis block per level but
# one latent, so collect all of its rows at the first block for that term.
# An HSGP or random-effect block inside a record component shares one
# plate-scoped latent across all members, so collect every member's rows at
# the first member's block.
function _rk_centering_block_rows(rows, plate_info)
    plates = Set(keys(plate_info))
    ids = [Int[] for _ in rows.blocks]
    first_group = Dict{Any,Int}()
    for (id, c) in pairs(rows.cells)
        b = rows.blocks[c.block]
        block = if b.family === :hsgp && b.kind === :basis
            part = _rk_centering_plate_part(b.term, plates)
            key = part !== nothing && haskey(plate_info[part.plate].hsgps, part.local_name) ?
                (:hsgp, part.plate, part.local_name) : (:hsgp, b.term)
            get!(first_group, key, b.block)
        elseif b.family === :ranef
            part = _rk_centering_plate_part(b.binding, plates)
            if part !== nothing && haskey(plate_info[part.plate].ranefs, part.local_name)
                get!(first_group, (:ranef, part.plate, part.local_name), b.block)
            else
                b.block
            end
        else
            b.block
        end
        push!(ids[block], id)
    end
    ids
end

# PreWarmupHMC needs endpoints independent of every charted effect. Use the
# fitted program's reads, including deterministic intermediates. A derivative
# at a particular draw could vanish even when the dependency is real. Follow
# each statement at most once, including plates with multiple output columns.
function _rk_centering_dependents!(affected, statements, block_reads)
    readers = Dict{Symbol,Vector{Int}}()
    for (i, stmt) in pairs(statements)
        for name in _rk_source_references(stmt, block_reads)
            push!(get!(Vector{Int}, readers, name), i)
        end
    end
    pending = collect(affected)
    visited = falses(length(statements))
    while !isempty(pending)
        for i in get(readers, pop!(pending), ())
            visited[i] && continue
            visited[i] = true
            for name in _rk_source_outputs!(Set{Symbol}(), statements[i])
                name in affected && continue
                push!(affected, name)
                push!(pending, name)
            end
        end
    end
    affected
end

function _rk_centering_check_scales!(kept, cx, rows, plates, skip!)
    any(c -> c.cell === nothing, rows.cells) || return
    block_reads = _rk_block_free_reads(_rk_retained_program(cx.rk).defs)
    outer = Set{Symbol}()
    members = Dict(plate => Set{Symbol}() for plate in keys(plates))
    for p in kept
        root = _rk_record_root(p.latent)
        push!(outer, root)
        if haskey(members, root)
            push!(members[root], Symbol(split(String(p.latent), '.'; limit=3)[2]))
        end
    end
    _rk_centering_dependents!(outer, cx.statements, block_reads)
    # A member's formal names are local. Only the actual arguments determine
    # which of them read charted effects outside the plate.
    for (plate, sub) in plates
        local_reads = members[plate]
        for (formal, actual) in sub.param_map
            isdisjoint(outer, _rk_source_symbols!(Set{Symbol}(), actual)) ||
                push!(local_reads, formal)
        end
        _rk_centering_dependents!(local_reads, sub.statements, block_reads)
    end
    filter!(kept) do p
        p.kind in (:hsgp, :rw) || return true
        affected = p.plate === nothing ? outer : members[p.plate]
        # All members and levels form a single chart entry. A dependency
        # anywhere in that array rules out charting the entire latent.
        # Inspect the shared scale inputs once per walk or HSGP member.
        for id in p.ids
            c = rows.cells[id]
            c.cell === nothing && c.term == 1 && c.level_index == 1 || continue
            for name in rows.blocks[c.block].reads
                name in affected || continue
                kind = p.kind === :rw ? "walk" : "HSGP"
                skip!(p.ids, "its $kind scale reads `$name`, which depends on a charted effect")
                return false
            end
        end
        true
    end
end

_rk_centering_with_feature(features, name) = name === nothing ? features : (features..., name)

function _rk_centering_coverage(total, design)
    seen = falses(total)
    for d in values(design), effect in d.effects
        seen[effect] = true
    end
    in_cells = count(seen)
    (; total, in_cells, outside_cells=total - in_cells)
end

"""
    rk_centering_cells(rk::RKBRMI; hsgp=true, hsgp_levels=false, fields=false,
                       cross_terms=false, population=false)
        -> (; model, plan, cells, design, skipped, coverage)

What ReactiveKernelsPPL's `jax_source(built, plan; cells)` needs to emit `rk`'s
program with its adaptive-centring cells as a runtime chart, so that a JAX
sampler (batched-nuts' online partial centering, for one) adapts them:

```julia
c = rk_centering_cells(rk)
src = jax_source(c.model, c.plan; cells = c.cells)
inputs = rk_bound_data(rk, src)        # prepare_data's inputs, as without cells
```

The module's `endpoints(q, chart, **prepared)` then gives, per covered latent,
the location and log scale of the map. Where the native wrapper has cells,
[`adaptive_centering_cells`](@ref) describes that map. For a computed scale
the chart reads the program's walk standard deviation or HSGP spectral scales
directly.
`to_model` / `from_model` map between chart and model
coordinates, and at a chart equal to each cell's `target` the module's log
density is the module's without `cells` (rkppl-use §14, "Adaptive affine
cells"; ReactiveKernels' guide "JAX partial centering").

- `model` and `plan`: `rk`'s program with each covered cell's location and log
  scale appended as definitions (RKPPL's `Base.merge`), built and bound to `rk`'s
  data as `rk.model` and [`rk_bound_plan`](@ref)`(rk)` are. The definitions read
  the program's own values: a random-effect cell's location is its predictor's
  population summands projected on its level's design, with least-squares
  weights that data-only definitions compute from the program's level index,
  design column (or factor column and fitted level) and population design (the
  module's `prepare_data` computes them). A term reads the population
  coefficient of its own column at weight 1 on every level, those without rows
  included. When a slope multiplies a model value, the rows have no fitted
  design to project on. Each term then reads its matching unbounded
  population coefficient directly, or centres on zero without one. The
  multiplier stays in the predictor and never enters the chart endpoints.
  The block's log scale is the log of its scale; an HSGP cell's log scale
  is the log of the spectral scales the program multiplies its basis weights
  by, floored smoothly at `exp(-150)` as the map states (for a grouped term a
  levels × basis functions array, each level's row those scales, which its
  levels share). `rk` is not modified,
  and `jax_source(rk.model, rk_bound_plan(rk))` emits what it did before. When
  no cell is covered, `model` and `plan` are `rk.model` and `rk_bound_plan(rk)`
  and `cells` is `nothing`, so the same call emits the module without a chart.
- `cells`: one entry per covered latent, keyed by its layout name (a submodel's
  latent by its scoped name, `var"b_g.z"`), `(; location, log_scale, target)`:
  the names of the appended definitions (`location` is `0.0` for a cell
  centred on 0) and the rows' compiled frame (0 for every RKBRMI block).
  An HSGP term's basis weights additionally carry `coupled=true`: the
  likelihood reads them only through the term's sum over the basis (a grouped
  term's, level by level), so the data hold them only in combination. A grouped
  `by = g` term's weights are one cell over its latent, levels × basis
  functions (`var"hsgp_t.z"`). Pass `cells` to PreWarmupHMC's `Target`
  as returned: a coupled cell makes its few-directions chart and target
  acceptance 0.95 the target's defaults (warmuphmc-use, the PreWarmupHMC
  chart route).
  A random-effect block's cell has no `coupled` entry: each level has its own
  observations.
  A zero-start `rw` walk's innovations additionally carry `coupled=true`:
  their likelihood reads their partial sums, while their endpoints depend
  only on the shared walk scale. The location is 0 and log scale `log(SD)`.
  An assignment such as `sd(mu, rw(t)) = exp(a)` gives log scale `a` at
  each draw. A single fitted step has no innovations.
  A correlated or Student-t block's endpoints are levels × terms arrays (a
  one-term Gaussian block's log scale is one value): cell `(g, k)`'s log scale
  is the rows' `log C[k, k] = log τ_k + log L[k, k] + log(w_g) / 2` (`w_g`
  the level's Student-t mixing weight), its location the rows' population
  location. The rows' map also adds `m`, the mean the level's earlier terms
  contribute through `C[k, l]`, which reads the same latent, and no cell
  endpoint may (RKPPL refuses a cell that reads its own coordinates;
  PreWarmupHMC requires endpoints of shared parameters only). By default a
  correlated block's chart centres each term on its population location at its
  conditional scale: at chart 1 its coordinate is the effect less `m`, whose
  prior is exactly `N(location, C[k, k])`. Derived scales (known values,
  bounds, R2D2) are the rows' log-scale atoms read as program values.
- For PreWarmupHMC 0.1.58 or later, `c = rk_centering_cells(rk; cross_terms=true)`
  also exposes `m` as a separate centre feature for each term after the first.
  Term `k` gets the vector `sum(C[k,j] * z[g,j] for j in 1:k-1)` over levels
  `g`, with the level's mixing weight included in `C`. The chart learns a
  coefficient for this feature. Pass `c.cells` to `Target(c.model, c.plan;
  cells=c.cells)`. Each multi-term block keeps one matrix and one cell key,
  with `columns` in term order. For each covered random-effect block,
  `c.design[key].cross_terms` lists `nothing` for term one and the feature
  names thereafter. Check `c.skipped` for rejected blocks. Use the default
  `cross_terms=false` for the affine JAX module or older samplers.
- For PreWarmupHMC 0.1.58 or later, `population=true` also charts the population
  coefficients whose prior scale is sampled: slopes under an R2D2 budget and
  Horseshoe draws, the `family = :pop` rows of `adaptive_centering_cells`. By
  default they are shared coordinates of the chart. A random-effect cell's
  location may still read them, which moves the group's cells and leaves the
  coefficients in the model's own frame. A cell covers a whole latent, so a
  coefficient with a constant prior scale in the same design, such as the
  intercept, is charted with its own location and scale. Several coefficients in
  one latent carry `coupled=true`: the data hold them only through the predictor.
  A cell's endpoints may not read a charted effect, so a random-effect term whose
  location reads one of these coefficients has location 0 and that location as a
  centre feature. The chart comes in levels, the coefficients before the group.
  `c.design[key].location_features` lists each term's feature, `nothing` where the
  location is an endpoint. A coefficient that cannot be charted is in `skipped`.
  The two keywords combine.
- `design`: per covered latent, `effects` lists the indices in the model's
  unconstrained vector in packed order: read the coordinates here, not through
  `rows`. Each matching position of `rows` is a row id of
  `adaptive_centering_cells(rk; hsgp, hsgp_levels, fields, population,
  cdar_coordinates=:innovations)` with the keyword values of this call, or
  `nothing` for a weight, innovation or coefficient with no native control.
  `adaptive_centering_cells` lists population rows by default and first, so
  without `population=false` its ids are shifted against a default chart's. For
  population coefficients `(; family = :pop, rows, margins, effects)`, with
  each coefficient's `(; predictor, coefficient)` in `margins`. For a random-effect block `(; family = :ranef, rows, grouping, level_index,
  levels, column, n_terms, columns, level_indices, margins, mixing, correlation,
  effects)`: `level_index` the per-row level index (`g_level`) its terms read
  (`nothing` when they read several), `level_indices` that index per term (an
  `|ID|` block over predictors on different row sets reads one per predictor,
  each into the joint level table), `levels` the fitted level
  table, `column` (one-term blocks only) the data column or model value of a slope (`nothing`
  for an intercept, `(; column, level)` for a factor slope, the indicator of that
  fitted level of the data column), `columns` that column per term, `margins` the rows'
  margins per term, `mixing` the Student-t mixing weights' program value
  (`nothing` for a Gaussian block) and `correlation` the sampled correlation
  factor's (`nothing` for one term or a known correlation), its `rows` in the
  latent's packed order, levels within each term. A walk has
  `(; family = :rw, rows, term, time, steps, order, effects)` with its term name,
  time column, fitted steps and walk order. An HSGP term has
  `(; family = :hsgp, rows, term, axes, basis, spectral_scale, group, levels, effects)`
  with the fitted basis (modes, centres, half-widths),
  the spectral scales, and for a grouped term its `by` column and fitted level
  table (`nothing` for an ungrouped term), its `rows` in the latent's packed
  order, levels within each basis function. The basis matrix itself has no
  program name: the program computes it inside the term's value kernel from
  `axes` and `basis`.
- `skipped`: each uncovered native row, computed-scale basis weight,
  computed-scale walk innovation or, with `population=true`, population
  coefficient whose sampled prior scale does not compile, as
  `(; cell, family, block, name, reason, effect)`. The model coordinate
  `effect` stays in its original frame. Without a native control both `cell`
  and `block` are `nothing`.
- `coverage`: counts of unconstrained model coordinates. `total` is the full
  dimension, `in_cells` counts distinct indices in the returned designs'
  `effects`, and `outside_cells` counts the rest. Even with an empty `skipped`,
  parameters such as scales and per-observation latents, and without
  `population=true` every population coefficient, can be outside the
  cells. With no cells, `outside_cells == total`.

Covered: random-effect blocks, Gaussian or Student-t, of one term or
correlated terms (a sampled or known correlation, an `|ID|` block shared across
predictors included, also when the predictors read its levels on different row
sets through their own grouping columns, `(1 | p | a_g)` beside `(1 | p | b_g)`,
joined by label: there each term is centred on its matched population
coefficient alone at every level, or on 0 without one, as the native rows
centre it; nothing is projected on a joined block's levels), with sampled,
bounded, known or R2D2-derived scales,
each term centred on 0 or on its
predictor's unbounded population coefficients (including a lone scalar
intercept, numeric columns, `factor(...)` levels, and the predictor's column of
the joint coefficients of a design several predictors share) projected on each
level's design: every random-effect column of the grouping on that predictor, `(1 + x |
g)`, `(1 + factor(f) | g)` and `||` blocks included; the innovations of zero-start
`rw` walks of order 1 or 2 whose SD is the exp of one coordinate or
assigned from shared model values, and the
basis weights of HSGP terms, ungrouped or grouped (`by = g`, its levels sharing
the term's hyperparameters). When a model expression sets the amplitude or
length scale, the chart reads the term's spectral scales at the current draw
with the same smooth floor as for sampled scales. An expression that reads
another charted effect is listed in `skipped` for the whole latent.
Locations include the same population coefficients as `adaptive_centering_cells`,
including those under joint and whole-predictor R2D2 budgets.

Not covered,
each listed in `skipped` with its reason: random-effect columns the program
reads in another form, cells centred on containing groupings or `rw` walks,
stratified and multi-membership blocks, grouped HSGP level cells,
`car` and `cdar` cells. The cdar level frame has no cells, and its walks stay
in the emitted frame here. Without `population=true` so do the population
coefficients the native wrapper adapts, and `skipped` does not list them.
Sum-to-zero walks have no innovation cells. Where a zero-start walk's
assigned scale reads another charted effect, `skipped` lists each innovation
with the reason.

For a record component such as `curves[e.id] ~ trend(e)`, each member-level
HSGP basis-weight block (ungrouped vector `<plate>.<term>.beta_raw` or grouped
`by = g` matrix `<plate>.<term>.<weights>`, with `coupled = true`) and each
covered member random-effect block (`<plate>.<z>`) becomes one plate-scoped
chart cell over all members' packed draws in plate-then-column order (matching
ReactiveKernelsPPL's plate vector and matrix chart endpoints). Other
record-member rows (such as grouped HSGP level cells or unsupported block
forms) appear in `skipped` with their reason.

`hsgp`, `hsgp_levels` and `fields` follow `adaptive_centering_cells`. Needs ReactiveKernelsPPL
≥ 0.1.411 (scoped plate vector and matrix chart endpoints in `jax_source`'s
`cells`) and the ReactiveKernels extension.
"""
function rk_centering_cells(rk::RKBRMI; hsgp=true, hsgp_levels=false, fields=false,
                            cross_terms=false, population=false)
    names = String.(_rk_layout_coordinate_names(rk))
    # This chart leaves every cdar walk in its emitted frame (below), so read
    # the per-innovation rows: there, a block on the walk's predictor is a plain
    # random-effect row, not a contrast of the level frame.
    cx = _rk_centering_context(rk, names)
    rows = _rk_centering_rows(cx; hsgp, hsgp_levels, fields, population)
    skipped = NamedTuple[]
    skip!(ids, reason) = for id in ids
        c = rows.cells[id]
        block = c.cell === nothing ? nothing : c.block
        push!(skipped, (; c.cell, c.family, block, c.name, reason, c.effect))
    end
    covered = NamedTuple[]
    if population
        populations, left_out = _rk_centering_populations(cx, rows,
            findall(c -> c.family === :pop, rows.cells))
        append!(covered, populations)
        for (id, effect, reason) in left_out
            id == 0 ? push!(skipped, (; cell=nothing, family=:pop, block=nothing,
                name=names[effect], reason, effect)) : skip!((id,), reason)
        end
    end
    plate_info = _rk_centering_plate_info(cx)
    plates = Set(keys(plate_info))
    all_plates = Set(r.declaration for r in cx.records if r.kind === :cell_component)
    for (b, ids) in zip(rows.blocks, _rk_centering_block_rows(rows, plate_info))
        (isempty(ids) || b.family === :pop) && continue
        part = b.family === :hsgp && b.kind === :basis ?
            _rk_centering_plate_part(b.term, plates) :
            b.family === :ranef ? _rk_centering_plate_part(b.binding, plates) : nothing
        if part !== nothing
            sub = plate_info[part.plate]
            p = b.family === :hsgp ?
                _rk_centering_member_hsgp(cx, rows, b, ids, sub, part.local_name, plates) :
                _rk_centering_member_ranef(cx, rows, sub, part.local_name, ids, plates; cross_terms)
            p isa AbstractString ? skip!(ids, p) : push!(covered, p)
            continue
        end
        if b.family in (:ranef, :hsgp) && _rk_record_root(b.binding) in all_plates
            skip!(ids, b.family === :hsgp && b.kind !== :basis ?
                "a grouped HSGP term's level cells (correlated levels)" :
                "record member `$(b.binding)` has no plate submodel layout the bridge reads")
            continue
        end
        p = b.family === :ranef ? _rk_centering_ranef(cx, rows, b, ids) :
            b.family === :hsgp && b.kind === :basis ? _rk_centering_hsgp(cx, rows, b, ids) :
            b.family === :hsgp ? "a grouped HSGP term's level cells (correlated levels)" :
            b.family === :rw ? _rk_centering_rw(cx, rows, b, ids) :
            "a `$(b.family)` cell, not in this bridge's first round"
        p isa AbstractString ? skip!(ids, p) : push!(covered, p)
    end
    # The location weights, checked against the rows on the program's data.
    needed = Symbol[]
    for p in covered
        if p.kind === :ranef
            p.table === nothing || push!(needed, p.table)
            for t in p.terms
                t.population === nothing && continue
                port = p.plate === nothing ? identity : s -> _rk_centering_member_port(p.sub, s)
                push!(needed, port(t.read.level))
                append!(needed, (port(c) for c in _rk_centering_term_reads(t)))
                for c in t.population.components
                    append!(needed, (port(r) for r in _rk_centering_design_reads(c)))
                end
                append!(needed, (port(f.codes) for f in t.population.factors))
            end
        elseif p.kind === :hsgp && p.table !== nothing
            push!(needed, p.table)
        end
    end
    unique!(needed)
    values = isempty(needed) ? (;) : _rk_centering_values(rk, Tuple(needed))
    kept = NamedTuple[]
    for p in covered
        why = p.kind === :ranef ?
                (p.plate === nothing ? _rk_centering_check_weights(cx, rows, p, values) :
                    _rk_centering_check_member_weights(rows, p, values)) :
            p.kind === :hsgp ? _rk_centering_check_levels(p, values) : nothing
        why === nothing ? push!(kept, p) : skip!(p.ids, why)
    end
    _rk_centering_check_scales!(kept, cx, rows, plate_info, skip!)
    sort!(skipped; by=s -> (something(s.cell, typemax(Int)), s.effect))
    isempty(kept) && return (; model=rk.model, plan=rk_bound_plan(rk), cells=nothing,
        design=(;), skipped, coverage=_rk_centering_coverage(length(names), (;)))
    charted = Set{Int}(i for p in kept if p.kind === :pop for i in p.effects)
    definitions = Any[]
    specs = Pair{Symbol,Any}[]
    designs = Pair{Symbol,Any}[]
    for p in kept
        key = _rk_centering_key(p.latent)
        if p.kind === :pop
            defs, location, log_scale = _rk_centering_population_definitions!(cx, p, key)
            append!(definitions, defs)
            cell = (; location, log_scale, p.target)
            # The data hold several coefficients of one design only in combination.
            push!(specs, p.latent => length(p.effects) > 1 ? (; cell..., coupled=true) : cell)
            push!(designs, p.latent => (; family=:pop, rows=p.controls, p.margins, p.effects))
            continue
        end
        population && p.kind === :ranef &&
            (p = (; p..., featured=_rk_centering_featured_terms(rows, p, charted)))
        defs, location, log_scale = p.kind === :ranef && p.plate !== nothing ?
            _rk_centering_member_ranef_definitions!(cx, p, key) :
            p.kind in (:ranef, :rw) ?
            _rk_centering_ranef_definitions!(cx, p, key) :
            _rk_centering_hsgp_definitions!(cx, p, key)
        append!(definitions, defs)
        target = p.kind in (:ranef, :rw) ? Float64(p.b.target) : Float64(first(p.b.target))
        cell = (; location, log_scale, target)
        # The data hold an HSGP term's basis weights, like a walk's innovations
        # (marked on the next line), only in combination.
        p.kind === :hsgp && (cell = (; cell..., coupled=true))
        effects = Int[rows.cells[id].effect for id in p.ids]
        controls = [rows.cells[id].cell for id in p.ids]
        design = p.kind === :ranef ? _rk_centering_ranef_design(p, controls) :
            p.kind === :rw ?
            (; family=:rw, rows=controls, term=p.b.binding, time=p.record.time,
               steps=p.record.steps, order=p.record.order) :
            (; family=:hsgp, rows=controls, term=p.term, axes=p.record.axes,
               basis=p.basis, spectral_scale=p.spectral, group=p.record.group,
               levels=p.table)
        design = (; design..., effects)
        if p.kind === :ranef && (cross_terms || population)
            features = ntuple(Returns(()), p.n_terms)
            if population
                locations = _rk_centering_location_features!(definitions, cx, p, key)
                design = (; design..., location_features=locations)
                features = map(_rk_centering_with_feature, features, locations)
            end
            if cross_terms
                crossed = _rk_centering_cross_terms!(definitions, cx, p, key)
                design = (; design..., cross_terms=crossed)
                features = map(_rk_centering_with_feature, features, crossed)
            end
            if p.n_terms == 1
                isempty(only(features)) ||
                    (cell = (; cell..., centre_features=only(features)))
            elseif cross_terms || any(!isempty, features)
                cell = (; cell..., columns=map(
                    f -> isempty(f) ? (;) : (; centre_features=f), features))
            end
        end
        push!(specs, p.latent => (p.kind === :rw ? (; cell..., coupled=true) : cell))
        push!(designs, p.latent => design)
    end
    built = _rk_centering_build(rk, Expr(:block, definitions...))
    # The rows index `rk.model`'s layout. A binding with coordinates of its own
    # (a `resample_groups` replay) packs others, which the rows do not describe.
    String.(_rk_centering_coordinate_names(built.model)) == names || error(
        "rk_centering_cells: `rk`'s binding packs other coordinates than `rk.model`'s " *
        "layout, which `adaptive_centering_cells(rk)` indexes (a `resample_groups` " *
        "replay binds coordinates of its own); call it on a backend whose binding " *
        "built its model, such as the fit")
    design = NamedTuple{Tuple(first.(designs))}(Tuple(last.(designs)))
    (; model=built.model, plan=built.plan,
       cells=NamedTuple{Tuple(first.(specs))}(Tuple(last.(specs))),
       design, skipped, coverage=_rk_centering_coverage(length(names), design))
end

# Implemented by the ReactiveKernels extension: layout entries by name, the
# values of named data and data-only definitions in `rk_bound_plan(rk)`, the
# program with appended definitions built and bound as `rk`'s, and a build's
# packed coordinate names.
function _rk_centering_entries end
function _rk_centering_values end
function _rk_centering_build end
function _rk_centering_coordinate_names end
