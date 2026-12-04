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

function _sb_condition_site(sb, body, producers, declarations, group, response)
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
    block = only(blocks)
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
    profile = _brm_condition_profile(reading, body, producers, term, fail)
    (; block, family, simple, reading..., profile)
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
function _sb_condition_order(body, producers, changed, redrawn=Dict{Int,Symbol}())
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
        haskey(redrawn, i) && throw(ArgumentError("condition_groups: a measurement " *
            "profile, SD or shape depends on the redrawn grouping `$(redrawn[i])`, whose " *
            "levels the reading would have to condition jointly"))
        i in independent && return
        push!(independent, i)
        foreach(prior_input, prerequisites(i))
        append_once(i)
    end
    for i in eachindex(body)
        i in changed && foreach(prior_input, prerequisites(i))
        append_once(i)
    end
    Expr(:block, ordered...)
end
