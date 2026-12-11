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
# from the program's level index, design column and population design; its log
# scale reads the block's scale; an HSGP cell's log scale reads the spectral
# scale the program multiplies the weights by. Sizes stay inputs of those
# definitions (`runtime-model-dimensions`). `rk` and its program are never
# modified: the definitions go into a copy merged with RKPPL's `Base.merge`.

# ---- In-graph helpers ----------------------------------------------------------
#
# `@_brm_traceable` (src/ragged_rows.jl): Julia runs these typed methods, and
# `jax_source` translates the same bodies, the data-only ones into the module's
# `prepare_data`. Their names are imported into every program module
# (`_RK_SOURCE_IMPORTS`).

# Per grouping level `g`, the least-squares weight of each column of `X` on the
# level's one-column random-effect design `design` (all ones for an intercept):
# `W[g, j] = Σ design[i] * X[i, j] / Σ design[i]^2` over the rows `i` with
# `level[i] == g`. That is the weight `(Z_g \ X[I_g, j])` of adaptive centring's
# projected location (src/adaptive_centering_projection.jl) for a grouping with
# one design column; a column equal to the design has weight exactly 1. A level
# whose design is zero on all its rows, or that has no rows, has weight 0.
@_brm_traceable function brm_level_projection(level::AbstractVector, design::AbstractVector,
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
@_brm_traceable function _brm_level_code_slots(level::AbstractVector, codes::AbstractVector,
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
@_brm_traceable function _brm_level_code_width(slots::AbstractVector)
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
@_brm_traceable function brm_level_share_index(level::AbstractVector, codes::AbstractVector,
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
@_brm_traceable function brm_level_share_weights(level::AbstractVector, design::AbstractVector,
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

# An HSGP cell's log scale from the spectral scales `scale` the program
# multiplies its basis weights by: `log s` above `exp(-110)`, and adaptive
# centring's smooth floor at `exp(-150)` below (`_adaptive_hsgp_floor`, whose
# bounds `_ADAPTIVE_HSGP_LOG_SCALE_EXACT` and `_FLOOR` these literals are; the
# `adaptive_centering_cells` docstring states the map). A long length scale
# underflows a high frequency's scale to 0; it reads as the smallest normal
# Float64, whose log already lies on the floor, so the value and its gradient
# stay finite where the exact log would be `-Inf`.
@_brm_traceable function brm_centering_log_scale(scale::AbstractVector)
    value = log.(max.(scale, 2.2250738585072014e-308))
    shifted = value .+ 150.0
    ifelse.(value .> -110.0, value,
        -150.0 .+ (max.(shifted, 0.0) .+ log1p.(exp.(.-abs.(shifted)))))
end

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
    _RKCenteringContext(rk, names, assignments, calls, statements,
        _rk_centering_entries(rk.model), _rk_coordinate_records(rk; adaptive=true), taken)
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

# How the program reads a block: `R = B[L, 1]` or `R = B[L, 1] .* C`, with `L` a
# level index computed by `brm_level_indices` and `C` a data column (`nothing`
# for an intercept). `nothing` when it reads the block otherwise.
function _rk_centering_ranef_read(cx::_RKCenteringContext, binding::Symbol)
    found = nothing
    for (name, rhs) in cx.assignments
        column = nothing
        ref = rhs
        if Meta.isexpr(rhs, :call, 3) && rhs.args[1] === :.* && rhs.args[3] isa Symbol
            ref, column = rhs.args[2], rhs.args[3]
        end
        Meta.isexpr(ref, :ref, 3) && ref.args[1] === binding && ref.args[3] == 1 &&
            ref.args[2] isa Symbol || continue
        found === nothing || return nothing   # read twice: not this simple form
        found = (; name, level=ref.args[2], column)
    end
    found === nothing && return nothing
    index = get(cx.assignments, found.level, nothing)
    Meta.isexpr(index, :call) && index.args[1] === :brm_level_indices || return nothing
    found.column === nothing || haskey(cx.rk.plan.columns, found.column) || return nothing
    found
end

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
# name, scalar intercepts (an implicit constant design column), and factor
# reads `V[I]` of a `:population_block` coefficient `D` (`V` is
# `D` or `vcat(0.0, D)`) at integer codes `I`.
function _rk_centering_population(cx::_RKCenteringContext, read::Symbol)
    sums = [rhs for rhs in values(cx.assignments) if read in _rk_centering_summands(rhs)]
    length(sums) == 1 || return nothing
    components = NamedTuple[]
    factors = NamedTuple[]
    for s in _rk_centering_summands(only(sums))
        if s isa Symbol && any(r -> r.kind === :population &&
                r.declaration === s && isempty(get(r, :index, ())) &&
                r.coefficient === :Intercept, cx.records)
            # The row map uses only unbounded population coordinates.
            cx.entries[s].transform === :identity || continue
            push!(components, (; call=s, design=nothing, declaration=s, ncoef=1))
        elseif s isa Symbol && haskey(cx.calls, s)
            declaration = Symbol(s, ".beta_pop")
            indices = [r.index for r in cx.records if r.kind === :population &&
                       r.declaration === declaration]
            isempty(indices) && continue
            design = cx.calls[s].args[2]
            design isa Symbol || return nothing
            sort(indices) == [(j,) for j in 1:length(indices)] || return nothing
            push!(components, (; call=s, design, declaration, ncoef=length(indices)))
        elseif Meta.isexpr(s, :ref, 2) && s.args[2] isa Symbol
            vector, codes = s.args
            declaration, offset = vector isa Symbol ? (vector, 0) :
                Meta.isexpr(vector, :call, 3) && vector.args[1] === :vcat &&
                    vector.args[2] == 0.0 && vector.args[3] isa Symbol ?
                    (vector.args[3], 1) : (nothing, 0)
            declaration === nothing && continue
            any(r -> r.kind === :population_block && r.declaration === declaration,
                cx.records) || continue
            rhs = get(cx.assignments, codes, nothing)
            Meta.isexpr(rhs, :call) && rhs.args[1] in (:brm_prepared_indices,
                :brm_level_indices) || return nothing
            push!(factors, (; declaration, vector, codes, offset))
        end
    end
    (; components, factors)
end

# The grouping's random-effect blocks on `predictor`: adaptive centring projects
# a cell's location on all their columns at once (the level's design `Z_g`).
_rk_centering_group_columns(cx::_RKCenteringContext, group, predictor) =
    count(r -> r.kind in (:ranef, :stratified_ranef, :mm_ranef, :r2d2_ranef) &&
               r.group == group &&
               any(m -> first(m) === predictor, get(r, :margins, ())), cx.records)

# A directly sampled positive scale is a program value under both the ordinary
# exponential transform and a bounded transform. Read that value, rather than
# mistaking its unconstrained coordinate for log(scale) when a bound is nonzero.
function _rk_centering_scale(cx::_RKCenteringContext, b)
    ls = only(b.log_scales)
    direct = ls.constant == 0 && isempty(ls.unit) && isempty(ls.simplex) &&
        length(ls.linear) + length(ls.bounded) == 1
    direct || return "a block whose scale is known or composed from several " *
        "coordinates (such as R2D2), not one sampled positive program value"
    atom = isempty(ls.linear) ? only(ls.bounded) : only(ls.linear)
    atom.weight == 1 || return "a scale raised to a power, not one sampled program value"
    scale = _rk_centering_coordinate(cx, atom.coordinate)
    scale !== nothing && scale.transform in (:exp, :floored, :logistic, :interval, :bounded) ||
        return "its scale coordinate does not name a positive program value"
    scale
end

function _rk_centering_rw(cx::_RKCenteringContext, rows, b, ids)
    record = findfirst(r -> r.kind === :rw && r.declaration === b.binding, cx.records)
    record === nothing && return "its walk record is not available"
    record = cx.records[record]
    record.sum_to_zero && return "a sum-to-zero walk's path, not independent innovations"
    latent = Symbol(record.declaration, ".", record.locals.z)
    _rk_centering_whole(cx, latent, [rows.cells[i].effect for i in ids]) ||
        return _RK_CENTERING_NOT_WHOLE
    scale = _rk_centering_scale(cx, b)
    scale isa AbstractString && return scale
    # Each innovation has prior N(0, sigma); the partial sums couple their
    # likelihood, but neither endpoint reads another innovation.
    (; kind=:rw, b, ids, latent, scale, record, population=nothing)
end

function _rk_centering_ranef(cx::_RKCenteringContext, rows, b, ids)
    cells = rows.cells[ids]
    b.n_terms == 1 || return "a correlated block of $(b.n_terms) terms per level " *
        "(each cell is conditioned on its level's earlier terms)"
    isempty(b.mixing) || return "a Student-t block (each level's scale reads its " *
        "mixing weight)"
    scale = _rk_centering_scale(cx, b)
    scale isa AbstractString && return scale
    any(c -> !isempty(c.location.containers), cells) && return "centred on the cells " *
        "of a containing grouping (nested cells)"
    any(c -> !isempty(c.location.walks), cells) && return "centred on rw walk cells " *
        "(nested cells)"
    any(c -> any(t -> t.log_scale != 0, c.location.terms), cells) && return "centred " *
        "on a sum-to-zero rw walk's path, scaled by the walk's SD"
    record = findfirst(r -> r.kind === :ranef && _rk_adaptive_binding(r) === b.binding,
                       cx.records)
    record === nothing && return "its random-effect record is not an ordinary block"
    record = cx.records[record]
    latent = Symbol(record.z)
    _rk_centering_whole(cx, latent, [c.effect for c in cells]) ||
        return _RK_CENTERING_NOT_WHOLE
    # The location: 0 for a block centred on nothing, else the projection of the
    # predictor's population summands on each level's design.
    reads = Set{Int}(j for c in cells for j in Iterators.flatten(((c.location.coefficient,),
        (t.coordinate for t in c.location.terms))) if j != 0)
    read = _rk_centering_ranef_read(cx, b.binding)
    table = _rk_centering_level_table(cx, b.binding)
    if isempty(reads)
        return (; kind=:ranef, b, ids, latent, scale, read, table, population=nothing)
    end
    read === nothing && return "the program reads the block in a form the bridge " *
        "does not parse (not `b[level, 1]` or `b[level, 1] .* column`)"
    table === nothing && return "its levels are not read from a fitted level table"
    predictor = cells[1].margin.predictor
    n = _rk_centering_group_columns(cx, b.group, predictor)
    n == 1 || return "its grouping `$(b.group)` has $n random-effect columns on " *
        "`$predictor`, so its location is the fit on their joint level design"
    population = _rk_centering_population(cx, read.name)
    population === nothing && return "the program's population summands are not in " *
        "a form the bridge reads"
    covered = Dict{Int,Any}()
    for (k, c) in enumerate(population.components)
        e = cx.entries[c.declaration]
        e.size == c.ncoef || return "population coefficients `$(c.declaration)` have " *
            "$(e.size) coordinates for $(c.ncoef) records"
        for j in 1:e.size
            covered[e.offset + j - 1] = (; kind=:component, k, j, e.transform)
        end
    end
    for (k, f) in enumerate(population.factors)
        e = cx.entries[f.declaration]
        for l in 1:e.size
            covered[e.offset + l - 1] = (; kind=:factor, k, code=l + f.offset, e.transform)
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
    (; kind=:ranef, b, ids, latent, scale, read, table, population, covered)
end

# The definitions of a covered block: its weights (data-only), location and log
# scale. Returns the definitions and the endpoint names (or the constant 0.0).
function _rk_centering_ranef_definitions!(cx::_RKCenteringContext, p, key)
    defs = Any[]
    define!(base, rhs, doc) = (name = _rk_centering_name!(cx, string(base, "_", key));
        push!(defs, _rk_documented_definition(Expr(:(=), name, rhs),
            _RKDefinitionDoc(doc, LineNumberNode(0, Symbol("BayesianRegressionModels/src/rk_centering_cells.jl")))));
        name)
    log_scale = define!("centering_log_scale", Expr(:call, :log, p.scale.expr),
        "The log scale of `$(p.latent)`'s adaptive-centring cells: the log of the block's scale.")
    p.population === nothing && return defs, 0.0, log_scale
    n_levels = Expr(:call, :length, p.table)
    design = p.read.column === nothing ?
        Expr(:call, :ones, Expr(:call, :length, p.read.level)) : p.read.column
    summands = Any[]
    for c in p.population.components
        population_design = c.design === nothing ?
            Expr(:call, :ones, Expr(:call, :length, p.read.level), 1) : c.design
        columns = c.design === nothing ? "the constant intercept column" :
            "`$(c.design)`'s columns"
        weights = define!("centering_weights",
            Expr(:call, :brm_level_projection, p.read.level, design, population_design, n_levels),
            "Least-squares weights of $columns on each level's design " *
            "(data-only), the weights of `$(p.latent)`'s cell locations.")
        coefficient = _rk_centering_path(c.declaration)
        push!(summands, c.design === nothing ?
            Expr(:call, :.*, Expr(:call, :vec, weights), coefficient) :
            Expr(:call, :*, weights, coefficient))
    end
    for f in p.population.factors
        index = define!("centering_share_index",
            Expr(:call, :brm_level_share_index, p.read.level, f.codes, n_levels),
            "The codes of `$(f.declaration)` each level's rows hold (data-only).")
        weights = define!("centering_share_weights",
            Expr(:call, :brm_level_share_weights, p.read.level, design, f.codes, n_levels),
            "Least-squares weights of those codes on each level's design (data-only).")
        # `V[index]` gathers the codes' coefficients in the index table's
        # layout (a rank-2 gather; `jax_source` translates it from RK 0.1.463).
        push!(summands, Expr(:call, :vec, Expr(:call, :sum,
            Expr(:parameters, Expr(:kw, :dims, 2)),
            Expr(:call, :.*, weights, Expr(:ref, f.vector, index)))))
    end
    value = length(summands) == 1 ? only(summands) : Expr(:call, :.+, summands...)
    location = define!("centering_location", Expr(:call, :reshape, value, :(:), 1),
        "The location of `$(p.latent)`'s adaptive-centring cells: the population " *
        "summands projected on each level's design.")
    defs, location, log_scale
end

# The weights the location definitions compute, evaluated in Julia on the
# program's data with the same helpers, against the rows' map: per level, the
# coefficient at weight 1 and each term at its weight. A difference means the
# rows describe a map these definitions do not compute; the block is skipped.
function _rk_centering_check_weights(cx::_RKCenteringContext, rows, p, values)
    p.population === nothing && return nothing
    G = p.b.n_levels
    level = values[p.read.level]
    n_levels = length(values[p.table])
    n_levels == G || return "its program's level table holds $n_levels levels for " *
        "$G cells"
    design = p.read.column === nothing ? ones(length(level)) : Float64.(values[p.read.column])
    W = [brm_level_projection(level, design,
             c.design === nothing ? ones(length(level), 1) : values[c.design], n_levels)
         for c in p.population.components]
    for (k, c) in enumerate(p.population.components)
        size(W[k], 2) == c.ncoef || return "`$(c.design)` has $(size(W[k], 2)) " *
            "columns for $(c.ncoef) coefficients"
    end
    shares = [(brm_level_share_index(level, values[f.codes], n_levels),
               brm_level_share_weights(level, design, values[f.codes], n_levels))
              for f in p.population.factors]
    worst, at = 0.0, 0
    for (g, id) in enumerate(p.ids)
        c = rows.cells[id]
        expected = Dict{Int,Float64}()
        c.location.coefficient == 0 || (expected[c.location.coefficient] = 1.0)
        for t in c.location.terms
            expected[t.coordinate] = get(expected, t.coordinate, 0.0) + t.weight
        end
        computed = Dict{Int,Float64}()
        for (j, v) in p.covered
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
        "`$(rows.cells[p.ids[at]].level)` by $(worst) (relative)"
end

# ---- HSGP basis-weight blocks ------------------------------------------------

function _rk_centering_hsgp(cx::_RKCenteringContext, rows, b, ids)
    cells = rows.cells[ids]
    i = findfirst(r -> r.kind === :hsgp && r.declaration === b.term, cx.records)
    i === nothing && return "no HSGP record names the term"
    record = cx.records[i]
    record.grouped && return "a grouped (`by`) term: one latent holds every level's " *
        "basis weights"
    latent = Symbol(b.term, ".beta_raw")
    _rk_centering_whole(cx, latent, [c.effect for c in cells]) ||
        return _RK_CENTERING_NOT_WHOLE
    record.spectral isa Symbol || return "no program value holds its spectral scales"
    all(t -> t == b.target[1], b.target) || return "its basis functions have " *
        "different compiled frames"
    basis = record.fit isa Pair ? first(record.fit) : record.fit
    (; kind=:hsgp, b, ids, latent, record, basis,
       spectral=Symbol(b.term, ".", record.spectral))
end

function _rk_centering_hsgp_definitions!(cx::_RKCenteringContext, p, key)
    name = _rk_centering_name!(cx, string("centering_log_scale_", key))
    doc = "The log scale of `$(p.latent)`'s adaptive-centring cells: the log of the " *
        "spectral scales `$(p.spectral)`, floored smoothly at `exp(-150)`."
    def = _rk_documented_definition(Expr(:(=), name,
            Expr(:call, :brm_centering_log_scale, _rk_centering_path(p.spectral))),
        _RKDefinitionDoc(doc, LineNumberNode(0, Symbol("BayesianRegressionModels/src/rk_centering_cells.jl"))))
    Any[def], 0.0, name
end

# ---- The public call ---------------------------------------------------------

_rk_centering_key(latent::Symbol) = replace(String(latent), r"[^A-Za-z0-9_]" => "_")

"""
    rk_centering_cells(rk::RKBRMI; hsgp=true, hsgp_levels=false, fields=false)
        -> (; model, plan, cells, design, skipped)

What ReactiveKernelsPPL's `jax_source(built, plan; cells)` needs to emit `rk`'s
program with its adaptive-centring cells as a runtime chart, so that a JAX
sampler (batched-nuts' online partial centering, for one) adapts them:

```julia
c = rk_centering_cells(rk)
src = jax_source(c.model, c.plan; cells = c.cells)
inputs = rk_bound_data(rk, src)        # prepare_data's inputs, as without cells
```

The module's `endpoints(q, chart, **prepared)` then gives, per covered latent,
the location and log scale of the map [`adaptive_centering_cells`](@ref) states
for its rows, `to_model` / `from_model` map between chart and model
coordinates, and at a chart equal to each cell's `target` the module's log
density is the module's without `cells` (rkppl-use §14, "Adaptive affine
cells"; ReactiveKernels' guide "JAX partial centering").

- `model` and `plan`: `rk`'s program with each covered cell's location and log
  scale appended as definitions (RKPPL's `Base.merge`), built and bound to `rk`'s
  data as `rk.model` and [`rk_bound_plan`](@ref)`(rk)` are. The definitions read
  the program's own values: a random-effect cell's location is its predictor's
  population summands projected on its level's design, with least-squares
  weights that data-only definitions compute from the program's level index,
  design column and population design (the module's `prepare_data` computes
  them); its log scale is the log of the block's scale; an HSGP cell's log scale
  is the log of the spectral scales the program multiplies its basis weights
  by, floored smoothly at `exp(-150)` as the map states. `rk` is not modified,
  and `jax_source(rk.model, rk_bound_plan(rk))` emits what it did before. When
  no cell is covered, `model` and `plan` are `rk.model` and `rk_bound_plan(rk)`
  and `cells` is `nothing`, so the same call emits the module without a chart.
- `cells`: one entry per covered latent, keyed by its layout name (a submodel's
  latent by its scoped name, `var"b_g.z"`), `(; location, log_scale, target)`:
  the names of the appended definitions (`location` is `0.0` for a cell
  centred on 0) and the rows' compiled frame (0 for every RKBRMI block).
  An HSGP term's basis weights additionally carry `coupled=true`: the
  likelihood reads them only through the term's sum over the basis, so the
  data hold them only in combination. Pass `cells` to PreWarmupHMC's `Target`
  as returned: a coupled cell makes its few-directions chart and target
  acceptance 0.95 the target's defaults (warmuphmc-use, the PreWarmupHMC
  chart route).
  A random-effect block's cell has no `coupled` entry: each level has its own
  observations.
  A zero-start `rw` walk's innovations additionally carry `coupled=true`:
  their likelihood reads their partial sums, while their endpoints depend
  only on the shared walk scale. The location is 0 and log scale `log(SD)`.
- `design`: per covered latent, the program values that hold its design
  pieces, with `rows`, the row ids of `adaptive_centering_cells` it covers:
  for a random-effect block `(; family = :ranef, rows, grouping, level_index,
  levels, column)`: `level_index` the per-row level index (`g_level`), `levels`
  the fitted level table, `column` the data column of a slope (`nothing` for an
  intercept); for a walk `(; family = :rw, rows, term, time, steps, order)`:
  the term name, time column, fitted steps and walk order; for an HSGP term
  `(; family = :hsgp, rows, term, axes, basis,
  spectral_scale)`: the fitted basis (modes, centres, half-widths) and the
  spectral scales. The basis matrix itself has no program name: the program
  computes it inside the term's value kernel from `axes` and `basis`.
- `skipped`: every row of `adaptive_centering_cells(rk; hsgp, hsgp_levels,
  fields)` not covered, as `(; cell, family, block, name, reason)`. Those
  cells keep the model's coordinates, so the chart leaves them exact.

Covered: random-effect blocks with one term per level, a directly sampled
positive scale (including finite upper and nonzero lower bounds) and no
Student-t mixing, centred on 0 or on their
predictor's unbounded population coefficients (including a lone scalar
intercept, numeric columns and `factor(...)` levels) through a grouping with
one random-effect column on that predictor; the innovations of zero-start
`rw` walks of order 1 or 2 whose SD is the exp of one coordinate; and the
basis weights of ungrouped HSGP terms. Not covered,
each listed in `skipped` with its reason: correlated blocks, Student-t blocks,
known and R2D2 scales, `||` and other groupings with several
columns on one predictor, cells centred on containing groupings or `rw` walks,
stratified and multi-membership blocks, grouped HSGP terms and level cells,
`car` and `cdar` cells.
Walks with derived scales and sum-to-zero walks have no innovation rows in
`adaptive_centering_cells`, so this bridge does not add cells for them.

The keywords are those of `adaptive_centering_cells`. Needs ReactiveKernelsPPL
≥ 0.1.396 (Boolean `coupled` metadata in `jax_source`'s `cells`) and the
ReactiveKernels extension.
"""
function rk_centering_cells(rk::RKBRMI; hsgp=true, hsgp_levels=false, fields=false)
    names = String.(_rk_layout_coordinate_names(rk))
    rows = adaptive_centering_cells(rk, names; hsgp, hsgp_levels, fields)
    cx = _rk_centering_context(rk, names)
    skipped = NamedTuple[]
    skip!(ids, reason) = for id in ids
        c = rows.cells[id]
        push!(skipped, (; cell=c.cell, family=c.family, block=c.block, name=c.name, reason))
    end
    covered = NamedTuple[]
    for b in rows.blocks
        ids = [c.cell for c in rows.cells if c.block == b.block]
        isempty(ids) && continue
        p = b.family === :ranef ? _rk_centering_ranef(cx, rows, b, ids) :
            b.family === :hsgp && b.kind === :basis ? _rk_centering_hsgp(cx, rows, b, ids) :
            b.family === :hsgp ? "a grouped HSGP term's level cells (correlated levels)" :
            b.family === :rw ? _rk_centering_rw(cx, rows, b, ids) :
            "a `$(b.family)` cell, not in this bridge's first round"
        p isa AbstractString ? skip!(ids, p) : push!(covered, p)
    end
    # The location weights, checked against the rows on the program's data.
    needed = unique!(Symbol[s for p in covered if p.kind === :ranef && p.population !== nothing
        for s in Iterators.flatten(((p.read.level, p.table),
            p.read.column === nothing ? () : (p.read.column,),
            (c.design for c in p.population.components if c.design !== nothing),
            (f.codes for f in p.population.factors)))])
    values = isempty(needed) ? (;) : _rk_centering_values(rk, Tuple(needed))
    kept = NamedTuple[]
    for p in covered
        why = p.kind === :ranef ? _rk_centering_check_weights(cx, rows, p, values) : nothing
        why === nothing ? push!(kept, p) : skip!(p.ids, why)
    end
    sort!(skipped; by=s -> s.cell)
    isempty(kept) && return (; model=rk.model, plan=rk_bound_plan(rk), cells=nothing,
        design=(;), skipped)
    definitions = Any[]
    specs = Pair{Symbol,Any}[]
    designs = Pair{Symbol,Any}[]
    for p in kept
        key = _rk_centering_key(p.latent)
        defs, location, log_scale = p.kind in (:ranef, :rw) ?
            _rk_centering_ranef_definitions!(cx, p, key) :
            _rk_centering_hsgp_definitions!(cx, p, key)
        append!(definitions, defs)
        target = p.kind in (:ranef, :rw) ? Float64(p.b.target) : Float64(first(p.b.target))
        cell = (; location, log_scale, target)
        # The data hold an HSGP term's basis weights, like a walk's innovations
        # (marked on the next line), only in combination.
        p.kind === :hsgp && (cell = (; cell..., coupled=true))
        push!(specs, p.latent => (p.kind === :rw ? (; cell..., coupled=true) : cell))
        push!(designs, p.latent => (p.kind === :ranef ?
            (; family=:ranef, rows=p.ids, grouping=p.b.group,
               level_index=p.read === nothing ? nothing : p.read.level,
               levels=p.table, column=p.read === nothing ? nothing : p.read.column) :
            p.kind === :rw ?
            (; family=:rw, rows=p.ids, term=p.b.binding, time=p.record.time,
               steps=p.record.steps, order=p.record.order) :
            (; family=:hsgp, rows=p.ids, term=p.b.term, axes=p.record.axes,
               basis=p.basis, spectral_scale=p.spectral)))
    end
    built = _rk_centering_build(rk, Expr(:block, definitions...))
    # The rows index `rk.model`'s layout. A binding with coordinates of its own
    # (a `resample_groups` replay) packs others, which the rows do not describe.
    String.(_rk_centering_coordinate_names(built.model)) == names || error(
        "rk_centering_cells: `rk`'s binding packs other coordinates than `rk.model`'s " *
        "layout, which `adaptive_centering_cells(rk)` indexes (a `resample_groups` " *
        "replay binds coordinates of its own); call it on a backend whose binding " *
        "built its model, such as the fit")
    (; model=built.model, plan=built.plan,
       cells=NamedTuple{Tuple(first.(specs))}(Tuple(last.(specs))),
       design=NamedTuple{Tuple(first.(designs))}(Tuple(last.(designs))), skipped)
end

# Implemented by the ReactiveKernels extension: layout entries by name, the
# values of named data and data-only definitions in `rk_bound_plan(rk)`, the
# program with appended definitions built and bound as `rk`'s, and a build's
# packed coordinate names.
function _rk_centering_entries end
function _rk_centering_values end
function _rk_centering_build end
function _rk_centering_coordinate_names end
