
_condition_error(group, response, message) =
    throw(ArgumentError("condition_groups ($group=:$response): $message"))

function _sb_condition_site(sb, body, producers, declarations, group, response)
    fail(msg) = _condition_error(group, response, msg)
    obs = filter(d -> d.role === :observation && d.data_source === response &&
        isempty(d.context), declarations)
    length(obs) == 1 && !(response in sb.held_out) ||
        fail("the replay must supply one observed model-scope Normal response named `$response`")
    measurement = only(obs)
    measurement.family === :normal && length(measurement.arguments) == 2 &&
        isempty(measurement.keywords) || fail("expected an ordinary Normal response")
    predictor, noise = measurement.arguments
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
    index = block.keywords.group_idx
    term = block.target
    if !simple
        # The single margin must enter the row mean with unit loading.
        gather = Expr(:ref, term, index, 1)
        rows = [s.args[1] for s in body if Meta.isexpr(s, :(=), 2) && s.args[2] == gather]
        length(rows) == 1 || fail("the selected margin must be an intercept with unit loading")
        term = only(rows)
    end
    haskey(producers, predictor) || fail("the Normal mean must be a row predictor")
    mean_stmt = body[producers[predictor]]
    Meta.isexpr(mean_stmt, :(=), 2) && mean_stmt.args[1] === predictor ||
        fail("the Normal mean must be an identity predictor containing the selected intercept")
    # Remove precisely one additive summand. A slope, link or interaction
    # involving the block cannot be treated as a unit-loading observation.
    terms = Any[]
    function summands(x)
        if Meta.isexpr(x, :call) && x.args[1] === :+
            foreach(summands, x.args[2:end])
        else
            push!(terms, x)
        end
    end
    summands(mean_stmt.args[2])
    count(==(term), terms) == 1 || fail("the Normal mean must include the intercept exactly once")
    filter!(!=(term), terms)
    profile = isempty(terms) ? 0. : length(terms) == 1 ? only(terms) : Expr(:call, :+, terms...)
    (; block, family, simple, noise, profile)
end


# Move just the required profile and noise producers ahead of their intercept.
# Other statements, including scoped submodels, keep their original ordering.
function _sb_condition_order(body, producers, changed)
    prerequisites(i) = sort!([producers[k] for k in
        _sb_read_symbols!(Set{Symbol}(), body[i].args[end]) if haskey(producers, k)])
    ordered = Any[]
    emitted = BitSet()
    # A shared upstream profile (e.g. a fitted area effect) only needs to be
    # visited once. An input depending on any selected intercept would require
    # joint conditioning or a non-Gaussian update.
    independent = BitSet()
    function append_once(i)
        i in emitted && return
        push!(ordered, body[i])
        push!(emitted, i)
    end
    function prior_input(i)
        i in changed && throw(ArgumentError("condition_groups: a measurement profile or SD " *
            "depends on a conditioned intercept; the selected updates must be independent"))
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
