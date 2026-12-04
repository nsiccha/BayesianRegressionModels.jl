_condition_error(group, response, message) =
    throw(ArgumentError("condition_groups ($group=:$response): $message"))

# The additive summands of a predictor's right-hand side.
function _sb_condition_summands(x)
    terms = Any[]
    function walk(y)
        if Meta.isexpr(y, :call) && y.args[1] in (:+, :.+)
            foreach(walk, y.args[2:end])
        else
            push!(terms, y)
        end
    end
    walk(x)
    terms
end

_sb_condition_sum(terms) = isempty(terms) ? 0. : length(terms) == 1 ? only(terms) :
    Expr(:call, :+, terms...)

# The right-hand side of the assignment producing `name`, or `nothing`.
function _sb_condition_rhs(body, producers, name)
    name isa Symbol && haskey(producers, name) || return nothing
    stmt = body[producers[name]]
    Meta.isexpr(stmt, :(=), 2) && stmt.args[1] === name ? stmt.args[2] : nothing
end

# How the selected reading observes its level. A Normal reading's mean is an
# identity predictor; a count reading's log mean is a log-link predictor (or the
# log-scale argument of a fused `_log` family).
const _SB_CONDITION_COUNT_FAMILIES = (; poisson=1, poisson_log=1,
                                       neg_binomial_2=3, neg_binomial_2_log=3)

function _sb_condition_reading(measurement, body, producers, fail)
    family = measurement.family
    if family === :normal
        length(measurement.arguments) == 2 && isempty(measurement.keywords) ||
            fail("expected an ordinary Normal response")
        location, noise = measurement.arguments
        return (; kind=:normal, location, noise, shape=nothing, code=0)
    end
    family isa Symbol && haskey(_SB_CONDITION_COUNT_FAMILIES, family) || fail(
        "the reading must be a Normal response, or a Poisson or NegativeBinomial2 count " *
        "with a log link; `$family` is not supported")
    isempty(measurement.keywords) || fail("expected an ordinary $family response")
    code = _SB_CONDITION_COUNT_FAMILIES[family]
    arity = code == 1 ? 1 : 2
    length(measurement.arguments) == arity || fail("expected an ordinary $family response")
    mean = first(measurement.arguments)
    shape = code == 3 ? measurement.arguments[2] : nothing
    if family in (:poisson, :neg_binomial_2)
        rhs = _sb_condition_rhs(body, producers, mean)
        Meta.isexpr(rhs, :call, 2) && rhs.args[1] === :exp && rhs.args[2] isa Symbol ||
            fail("the count's mean must be a log-link predictor (`log($mean) ~ …`)")
        mean = rhs.args[2]
    end
    mean isa Symbol || fail("the count's log mean must be a predictor")
    (; kind=:count, location=mean, noise=nothing, shape, code)
end

# The reading's location without the selected term: `location` is a predictor
# whose summands contain `term`, either directly or through one summand that is
# itself an identity predictor containing it (`offset(theta)` in a log mean).
function _sb_condition_profile(body, producers, location, term, fail)
    rhs = _sb_condition_rhs(body, producers, location)
    isnothing(rhs) && fail("the reading's location `$location` must be a predictor " *
                           "containing the selected intercept")
    _sb_condition_remove(body, producers, _sb_condition_summands(rhs), term, fail)
end

# The sum of the summands `outer` without `term`, which they contain once,
# directly or through one summand that is an identity predictor containing it.
function _sb_condition_remove(body, producers, outer, term, fail)
    count(==(term), outer) == 1 && return _sb_condition_sum(filter(!=(term), outer))
    count(==(term), outer) == 0 || fail("the reading's location must include the intercept exactly once")
    carriers = [x for x in outer if x isa Symbol &&
                (inner = _sb_condition_rhs(body, producers, x); !isnothing(inner) &&
                 term in _sb_condition_summands(inner))]
    length(carriers) == 1 || fail("the reading's location must include the intercept once, " *
        "directly or through one unit `offset` of a predictor containing it")
    carrier = only(carriers)
    count(==(carrier), outer) == 1 || fail("the reading's location must include `$carrier` once")
    inner = _sb_condition_summands(_sb_condition_rhs(body, producers, carrier))
    count(==(term), inner) == 1 || fail("`$carrier` must include the intercept exactly once")
    _sb_condition_sum(vcat(filter(!=(carrier), outer), filter(!=(term), inner)))
end

# An independent Gaussian intercept block of the program, and the term it adds
# to its rows: the block itself (`ranef_intercept`), or the one row gather of a
# single-margin correlated block, which must enter with unit loading.
function _sb_condition_intercept(sb, body, block, fail)
    family = _ranef_declared_family(block, sb.bindings)
    simple = family === :ranef_intercept
    simple || (family in (:ranef_correlated_draws, :ranef_correlated_draws_generic) &&
        sb.data[block.keywords.n_terms] == 1) ||
        fail("the selected group must be a single independent Gaussian intercept")
    term = block.target
    if !simple
        # The single margin must enter the row mean with unit loading.
        gather = Expr(:ref, term, block.keywords.group_idx, 1)
        rows = [s.args[1] for s in body if Meta.isexpr(s, :(=), 2) && s.args[2] == gather]
        length(rows) == 1 || fail("the selected margin must be an intercept with unit loading")
        term = only(rows)
    end
    (; block, family, simple, term)
end

# `redrawn` maps each block a redrawn grouping's prior draws to that grouping.
function _sb_condition_site(sb, body, producers, declarations, group, response,
        redrawn=Dict{Symbol,Symbol}())
    fail(msg) = _condition_error(group, response, msg)
    obs = filter(d -> d.role === :observation && d.data_source === response &&
        isempty(d.context), declarations)
    length(obs) == 1 && !(response in sb.held_out) ||
        fail("the replay must supply one observed model-scope response named `$response`")
    reading = _sb_condition_reading(only(obs), body, producers, fail)
    blocks = filter(declarations) do d
        entry = get(sb.preproc, get(d.keywords, :group_idx, nothing), nothing)
        d.role === :prior && entry isa PreprocEntry && entry.raw_ref === group
    end
    length(blocks) == 1 || fail("expected one independent Gaussian intercept grouped by `$group`")
    intercept = _sb_condition_intercept(sb, body, only(blocks), fail)
    profile = _brm_condition_profile(reading, body, producers, intercept.term, fail)
    reads(x) = _brm_condition_reads(body, producers, x)
    target = intercept.block.target
    aux = something(reading.noise, reading.shape, 0.)
    # Deviations of the reading from its level, drawn jointly with it: the
    # location the level is read at is the profile without them.
    deviation = _sb_condition_deviation(sb, body, producers, declarations, profile, redrawn, fail)
    if deviation !== nothing
        devs = Set(b.target for b in deviation.blocks)
        for name in sort!(collect(intersect(reads(aux), devs)); by=string)
            fail("the reading's $(reading.code == 0 ? "SD" : "shape") reads its deviation `$name`")
        end
        profile = deviation.rest
        redrawn = filter(p -> !(first(p) in devs), redrawn)
    end
    name = _brm_condition_outer(reads, reading, aux, profile, target, redrawn, group, fail)
    outer = nothing
    if name !== nothing
        fail_outer = msg -> fail("the redrawn `$(redrawn[name])` it reads: $msg")
        block = only(d for d in declarations if d.role === :prior && d.target === name)
        outer = _sb_condition_intercept(sb, body, block, fail_outer)
        rest = _brm_condition_rest(body, producers, reads, profile, outer.term,
            union(keys(redrawn), (target,)), group, redrawn[name], fail, fail_outer)
        outer = (; outer..., group=redrawn[name], rest)
    end
    (; group, response, intercept..., reading..., profile, outer, deviation)
end

# The deviations a reading's location reads: one summand of redrawn
# single-margin blocks of one grouping, entering through data loadings, as
# `(0 + near | reading)` (one `ranef_slope`) or `(0 + near | reading) + (0 +
# coarse | reading)` (single-margin correlated blocks gathered by
# `rows_dot_product(Z, E[reading_idx, :])`, `E = hcat(b1[:, 1], b2[:, 1])`)
# emits. Each block is `(; block, target, family, z, loading)`: its declaration,
# standardized draw and the rows' loading on it (before its scale). `rest` is
# the profile without them; `nothing` when the reading reads none.
function _sb_condition_deviation(sb, body, producers, declarations, profile, redrawn, fail)
    function block_of(name, slope)
        haskey(redrawn, name) || return nothing
        k = findfirst(d -> d.role === :prior && d.target === name, declarations)
        k === nothing && return nothing
        d = declarations[k]
        family = _ranef_declared_family(d, sb.bindings)
        ok = slope ? family === :ranef_slope :
            family in (:ranef_correlated_draws, :ranef_correlated_draws_generic) &&
            sb.data[d.keywords.n_terms] == 1
        ok ? (; block=d, target=name, family, z=slope ? :xi : :z_flat) : nothing
    end
    found = Any[]
    for t in _sb_condition_summands(profile)
        t isa Symbol || continue
        b = block_of(t, true)
        if b !== nothing
            push!(found, (; term=t, index=b.block.keywords.group_idx,
                blocks=Any[(; b..., loading=:($(b.block.keywords.Z)[:, 1]))]))
            continue
        end
        rhs = _sb_condition_rhs(body, producers, t)
        Meta.isexpr(rhs, :call, 3) && rhs.args[1] === :rows_dot_product || continue
        Z, gather = rhs.args[2], rhs.args[3]
        Meta.isexpr(gather, :ref, 3) && gather.args[1] isa Symbol && gather.args[3] === :(:) ||
            continue
        E = _sb_condition_rhs(body, producers, gather.args[1])
        Meta.isexpr(E, :call) && E.args[1] === :hcat || continue
        blocks = Any[]
        for (k, column) in enumerate(E.args[2:end])
            b = Meta.isexpr(column, :ref, 3) && column.args[1] isa Symbol &&
                column.args[2] === :(:) && column.args[3] == 1 ? block_of(column.args[1], false) :
                nothing
            b === nothing && (blocks = nothing; break)
            push!(blocks, (; b..., loading=:($Z[:, $k])))
        end
        blocks === nothing || push!(found, (; term=t, index=gather.args[2], blocks))
    end
    isempty(found) && return nothing
    length(found) == 1 || fail("the reading reads deviations of several groupings, " *
        "$(join(("`$(f.term)`" for f in found), ", ")); at most one is drawn jointly with it")
    deviation = only(found)
    all(b -> b.block.keywords.group_idx == deviation.index, deviation.blocks) ||
        fail("the deviations `$(deviation.term)` must share one grouping")
    groups = unique(redrawn[b.target] for b in deviation.blocks)
    (; group=only(groups), deviation...,
     rest=_sb_condition_sum(filter(!=(deviation.term), _sb_condition_summands(profile))))
end

# Every name `x` reads, through the assignments that produce them.
function _brm_condition_reads(body, producers, x, seen=Set{Symbol}())
    for name in _rk_source_symbols!(Set{Symbol}(), x)
        name in seen && continue
        push!(seen, name)
        rhs = _sb_condition_rhs(body, producers, name)
        rhs === nothing || _brm_condition_reads(body, producers, rhs, seen)
    end
    seen
end

"""
    _brm_condition_outer(reads, reading, aux, profile, block, redrawn, group, fail) -> name

Which redrawn block, if any, a reading's location reads besides the conditioned
`block`, whose new levels are then drawn jointly with the conditioned ones. Both
backends name blocks as their program does: `redrawn` maps each redrawn block to
its grouping column and `reads(x)` lists every name `x` reads. The reading's SD
or shape `aux` must read neither, and its location only once through the
conditioned intercept. At most one redrawn block may be read: `nothing` when
none is.
"""
function _brm_condition_outer(reads, reading, aux, profile, block, redrawn, group, fail)
    watched = union(keys(redrawn), (block,))
    for name in sort!(collect(intersect(reads(something(aux, 0.)), watched)); by=string)
        fail("the reading's $(reading.code == 0 ? "SD" : "shape") reads the effects " *
             "of `$name`, whose new levels are drawn")
    end
    block in reads(profile) &&
        fail("the reading reads `$block` other than through its intercept")
    others = sort!(collect(setdiff(intersect(reads(profile), keys(redrawn)), (block,)));
        by=string)
    length(others) > 1 && fail("the reading reads the redrawn " *
        "$(join(("`$o`" for o in others), ", ")); at most one, nesting `$group`, " *
        "is drawn jointly with it")
    isempty(others) ? nothing : only(others)
end

# The reading's location without the redrawn intercept `term` too: what the
# joint draw shifts both levels from. It must read no other drawn effect.
function _brm_condition_rest(body, producers, reads, profile, term, watched, group, outer_group,
        fail, fail_outer)
    rest = _sb_condition_remove(body, producers, _sb_condition_summands(profile), term, fail_outer)
    hit = sort!(collect(intersect(reads(rest), watched)); by=string)
    isempty(hit) || fail("the reading reads $(join(("`$h`" for h in hit), ", ")) " *
        "other than through the intercepts of `$group` and `$outer_group`")
    rest
end

# A redrawn grouping drawn jointly with one conditioned grouping is neither
# conditioned on a reading of its own nor drawn jointly with another.
function _brm_condition_check_joint(sites)
    for (a, s) in enumerate(sites)
        s.outer === nothing && continue
        s.outer.group in map(t -> t.group, sites) && _condition_error(s.group, s.response,
            "it reads `$(s.outer.group)`, whose levels are conditioned on a reading of their own")
        for t in sites[a+1:end]
            t.outer !== nothing && t.outer.group === s.outer.group && _condition_error(
                t.group, t.response, "`$(s.group)` is drawn jointly with the redrawn " *
                "`$(s.outer.group)` too; one redrawn grouping nests one conditioned grouping")
        end
    end
    sites
end

# The reading's location without the selected term, for either reading kind.
# A Normal reading's mean is the identity predictor holding the intercept: a
# slope, link or interaction involving the block cannot be treated as a
# unit-loading observation. A count's log mean may also carry it through one
# unit `offset` (`_sb_condition_profile`).
function _brm_condition_profile(reading, body, producers, term, fail)
    reading.kind === :normal ||
        return _sb_condition_profile(body, producers, reading.location, term, fail)
    haskey(producers, reading.location) || fail("the Normal mean must be a row predictor")
    rhs = _sb_condition_rhs(body, producers, reading.location)
    isnothing(rhs) && fail("the Normal mean must be an identity predictor containing the selected intercept")
    terms = _sb_condition_summands(rhs)
    count(==(term), terms) == 1 || fail("the Normal mean must include the intercept exactly once")
    _sb_condition_sum(filter(!=(term), terms))
end

# Move just the required profile, noise and shape producers ahead of their intercept.
# Other statements, including scoped submodels, keep their original ordering.
# `joint` are the redrawn blocks drawn jointly with a conditioned one: they and
# their own inputs, computed values such as the conditioned block's level count
# included, move ahead of it too (only a sampled parameter, its fitted scale,
# may be read before its statement). `deferred` are the deviations drawn given
# a conditioned level: they, and every statement reading them, wait until what
# they read has been emitted.
function _sb_condition_order(body, producers, changed, redrawn=Dict{Int,Symbol}(),
        joint=BitSet(), deferred=BitSet())
    prerequisites(i) = sort!([producers[k] for k in
        _sb_read_symbols!(Set{Symbol}(), body[i].args[end]) if haskey(producers, k)])
    ordered = Any[]
    emitted = BitSet()
    # A shared upstream profile (e.g. a fitted area effect) only needs to be
    # visited once. An input depending on any selected intercept, or on a
    # grouping redrawn from its prior, would require joint conditioning.
    independent = BitSet()
    function append_once(i)
        i in emitted && return
        push!(ordered, body[i])
        push!(emitted, i)
    end
    function prior_input(i)
        i in changed && throw(ArgumentError("condition_groups: a measurement profile, SD or shape " *
            "depends on a conditioned intercept; the selected updates must be independent"))
        # A level drawn from its prior and a reading conditioned on it would need
        # one joint conditional; drawing the reading's level given a prior draw
        # of the other is not that law.
        haskey(redrawn, i) && !(i in joint) && throw(ArgumentError("condition_groups: a measurement " *
            "profile, SD or shape depends on the redrawn grouping `$(redrawn[i])`, whose " *
            "levels the reading would have to condition jointly"))
        i in independent && return
        push!(independent, i)
        foreach(prior_input, prerequisites(i))
        append_once(i)
    end
    pending = Int[]
    function flush()
        progress = true
        while progress
            progress = false
            for (n, i) in pairs(pending)
                if all(k -> k == i || k in emitted, prerequisites(i))
                    deleteat!(pending, n)
                    append_once(i)
                    progress = true
                    break
                end
            end
        end
    end
    for i in eachindex(body)
        i in emitted && continue
        (i in changed || i in joint) && foreach(prior_input, prerequisites(i))
        if i in deferred || any(k -> k != i && !(k in emitted) && (k in deferred || k in pending),
                prerequisites(i))
            push!(pending, i)
        else
            append_once(i)
        end
        flush()
    end
    isempty(pending) || throw(ArgumentError("condition_groups: could not order " *
        "$(join((body[i].args[1] isa Symbol ? body[i].args[1] : body[i].args[2] for i in pending), ", "))"))
    Expr(:block, ordered...)
end
