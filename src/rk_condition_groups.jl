# src/rk_condition_groups.jl — `condition_groups` of the RKBRMI design binder:
# where each conditioned grouping's reading sits in the fitted RK program.
#
# The program's statements are read the way SBBRMI's are (src/condition_groups.jl),
# after removing the broadcast spelling RKPPL's emission uses. A conditioned
# grouping's new levels are drawn by `rk_new_population_effects` from their
# conditional given the design's readings (src/conditional_levels.jl), in a
# graph node that reads the reading's location at a zero effect of the
# conditioned grouping, its SD or shape, the rows' level positions and the
# grouping's fitted scale.

# RKPPL's spelling of the reading families SBBRMI names.
const _RK_CONDITION_FAMILIES = Dict{Any,Symbol}(:Normal => :normal, :Poisson => :poisson,
    :PoissonLog => :poisson_log, :NegativeBinomial2 => :neg_binomial_2,
    :NegativeBinomial2Log => :neg_binomial_2_log)

# A statement without the broadcast spelling: `f.(a, b)` is `f(a, b)` and
# `a .+ b` is `a + b`, so `.~` reads as `~`.
_rk_condition_undot(x) = x
function _rk_condition_undot(x::Expr)
    args = Any[_rk_condition_undot(a) for a in x.args]
    x.head === :. && length(args) == 2 && Meta.isexpr(args[2], :tuple) &&
        return Expr(:call, args[1], args[2].args...)
    if x.head === :call && args[1] isa Symbol
        name = String(args[1])
        dotted = length(name) > 1 && startswith(name, '.') ? Symbol(name[2:end]) : nothing
        dotted !== nothing && Base.isoperator(dotted) && (args[1] = dotted)
    end
    Expr(x.head, args...)
end

# The arguments of a distribution call in either spelling.
_rk_condition_call_arguments(x) = Meta.isexpr(x, :.) ? x.args[2].args : x.args[2:end]

Base.@nospecializeinfer function _rk_condition_program(@nospecialize(rk::RKBRMI))
    original = Any[_brm_undoc(s) for s in _rk_retained_program(rk).main.args
        if !(s isa LineNumberNode)]
    body = Any[_rk_condition_undot(s) for s in original]
    producers = Dict{Symbol,Int}()
    for (i, s) in pairs(body)
        if Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol
            producers[s.args[1]] = i
        elseif Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] isa Symbol
            producers[s.args[2]] = i
        end
    end
    (; original, body, producers)
end

# Every name `x` reads, through the assignments that produce them.
function _rk_condition_reads(body, producers, x, seen=Set{Symbol}())
    for name in _rk_source_symbols!(Set{Symbol}(), x)
        name in seen && continue
        push!(seen, name)
        rhs = _sb_condition_rhs(body, producers, name)
        rhs === nothing || _rk_condition_reads(body, producers, rhs, seen)
    end
    seen
end

# A block that is one independent Gaussian intercept per level, and the one
# statement that gathers it for the rows (`term = b_g[g_level, 1]`).
function _rk_condition_intercept(record, body, fail)
    record.kind === :ranef && length(record.margins) == 1 &&
        last(only(record.margins)) === :Intercept && record.L === nothing &&
        !haskey(record, :mixing) && !haskey(record, :joint_columns) &&
        record.scale isa Symbol ||
        fail("the selected group must be a single independent Gaussian intercept")
    block = _rk_record_root(record.z)
    readers = [s for s in body if !(Meta.isexpr(s, :call, 3) && s.args[1] === :~ &&
        s.args[2] === block) && block in _rk_source_symbols!(Set{Symbol}(), s)]
    gather = length(readers) == 1 ? only(readers) : nothing
    ok = Meta.isexpr(gather, :(=), 2) && gather.args[1] isa Symbol &&
        Meta.isexpr(gather.args[2], :ref, 3) && gather.args[2].args[1] === block &&
        gather.args[2].args[2] isa Symbol && gather.args[2].args[3] == 1
    ok || fail("the selected margin must be an intercept with unit loading")
    (; group=record.group, block, z=record.z, scale=record.scale,
        term=gather.args[1], index=gather.args[2].args[2])
end

"""
    _rk_condition_sites(rk, conditions, redrawn, held_out; prefix) -> Tuple

Each `group => response` of `condition_groups` in the program of `rk`: the
reading's family code and location port, its SD or shape expression (as the
program spells it), and the conditioned block's standardized draws, scale and
row positions. `redrawn` maps each block whose new levels the binder draws to
its grouping columns. A reading may read one of them besides its own grouping,
an intercept with unit loading that nests the conditioned grouping: its new
levels are then drawn jointly with the conditioned ones (`outer`).
"""
Base.@nospecializeinfer function _rk_condition_sites(@nospecialize(rk::RKBRMI), conditions,
        redrawn::AbstractDict, held_out)
    isempty(conditions) && return ()
    (; original, body, producers) = _rk_condition_program(rk)
    records = [r for r in _rk_coordinate_records(rk; adaptive=true)
        if r.kind in (:ranef, :mm_ranef, :r2d2_ranef)]
    reads(x) = _rk_condition_reads(body, producers, x)
    sites = map(conditions) do (group, response)
        fail(msg) = _condition_error(group, response, msg)
        observed = [i for (i, s) in pairs(body) if Meta.isexpr(s, :call, 3) &&
            s.args[1] === :~ && s.args[2] === response]
        length(observed) == 1 && !(response in held_out) ||
            fail("the replay must supply one observed model-scope response named `$response`")
        i = only(observed)
        law = body[i].args[3]
        Meta.isexpr(law, :call) || fail("expected an ordinary response")
        arguments = law.args[2:end]
        keywords = filter(a -> Meta.isexpr(a, (:kw, :parameters)), arguments)
        measurement = (; family=get(_RK_CONDITION_FAMILIES, law.args[1], law.args[1]),
            arguments=filter(a -> !Meta.isexpr(a, (:kw, :parameters)), arguments), keywords)
        reading = _sb_condition_reading(measurement, body, producers, fail)
        aux = reading.code == 1 ? nothing :
            _rk_condition_call_arguments(original[i].args[3])[2]
        blocks = [r for r in records if get(r, :group, nothing) === group]
        length(blocks) == 1 ||
            fail("expected one independent Gaussian intercept grouped by `$group`")
        site = _rk_condition_intercept(only(blocks), body, fail)
        profile = _brm_condition_profile(reading, body, producers, site.term, fail)
        watched = union(keys(redrawn), (site.block,))
        for name in intersect(reads(something(aux, 0.)), watched)
            fail("the reading's $(reading.code == 0 ? "SD" : "shape") reads the effects " *
                 "of `$name`, whose new levels are drawn")
        end
        site.block in reads(profile) &&
            fail("the reading reads `$(site.block)` other than through its intercept")
        others = sort!(collect(setdiff(intersect(reads(profile), keys(redrawn)),
            (site.block,))); by=string)
        outer = nothing
        if length(others) > 1
            fail("the reading reads the redrawn $(join(("`$o`" for o in others), ", ")); " *
                 "at most one, nesting `$group`, is drawn jointly with it")
        elseif length(others) == 1
            block = only(others)
            candidates = [r for r in records if get(r, :z, nothing) isa Symbol &&
                _rk_record_root(r.z) === block]
            fail_outer = msg -> fail("the redrawn `$block` it reads: $msg")
            length(candidates) == 1 ||
                fail_outer("expected one independent Gaussian intercept")
            outer = _rk_condition_intercept(only(candidates), body, fail_outer)
            rest = _sb_condition_remove(body, producers, _sb_condition_summands(profile),
                outer.term, fail_outer)
            hit = intersect(reads(rest), watched)
            isempty(hit) || fail("the reading reads $(join(("`$h`" for h in hit), ", ")) " *
                "other than through the intercepts of `$group` and `$(outer.group)`")
        end
        (; group, response, code=reading.code, location=reading.location, aux,
            site.block, site.z, site.scale, site.index, outer)
    end
    for (a, s) in enumerate(sites)
        s.outer === nothing && continue
        s.outer.group in first.(conditions) && _condition_error(s.group, s.response,
            "it reads `$(s.outer.group)`, whose levels are conditioned on a reading of their own")
        for t in sites[a+1:end]
            t.outer !== nothing && t.outer.block === s.outer.block && _condition_error(
                t.group, t.response, "`$(s.group)` is drawn jointly with the redrawn " *
                "`$(s.outer.group)` too; one redrawn grouping nests one conditioned grouping")
        end
    end
    Tuple(sites)
end

# `condition_groups` as `group => response` pairs.
function _rk_condition_pairs(conditions; prefix)
    conditions isa NamedTuple || conditions isa AbstractDict || throw(ArgumentError(
        "$prefix: `condition_groups` expects a NamedTuple such as `(site=:reading,)`"))
    pairs = [Symbol(g) => r for (g, r) in Base.pairs(conditions)]
    all(p -> last(p) isa Symbol, pairs) || throw(ArgumentError(
        "$prefix: each `condition_groups` reading must be the Symbol of a response"))
    sort!(pairs; by=first)
end
