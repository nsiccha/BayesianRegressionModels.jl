# Moved from src/population_model.jl: the definitions that use StanBlocks.

# The population variant of a random-effect submodel: the same statements under
# the same internal names, returning `0.0 *` the block's effects.
function _sb_population_ranef(base::StanBlocks.SlicModel, family::Symbol)
    body = _sb_plan_copy(base.model)
    at = Meta.isexpr(body, :block) ?
        findfirst(s -> Meta.isexpr(s, :return), body.args) : nothing
    isnothing(at) && error(
        "population_model: random-effect submodel `$family` has no top-level `return`")
    returned = only(body.args[at].args)
    body.args[at] = Expr(:return, :(0.0 * $returned))
    _sb_slic(body, deepcopy(base.data), base.mod, base.observations)
end

# The submodel a random-effect declaration calls: a spliced value (configured
# priors) or the name of one of BRM's submodels.
_sb_population_submodel(head::StanBlocks.SlicModel, _mod, _block) = head

function _sb_population_submodel(head::Symbol, mod::Module, block)
    value = isdefined(mod, head) ? getfield(mod, head) :
            isdefined(@__MODULE__, head) ? getfield(@__MODULE__, head) : nothing
    value isa StanBlocks.SlicModel || error(
        "population_model: block `$(block.binding)` is emitted by `$head`, which ",
        "does not resolve to a SLIC submodel")
    value
end

# A record member's own grouped HSGP lives in the member's native submodel,
# which the parent's plate calls as a value: rewrite that submodel's weights
# (and hyper effects) to `0.0 * …` and rebuild it, for every member at once.
function _sb_population_member_hsgp(body::Expr, blocks)
    isempty(blocks) && return body
    hits = Dict(b.weights => 0 for b in blocks)
    function rewrite(x)
        if x isa StanBlocks.SlicModel
            owned = [b for b in blocks
                     if any(s -> Meta.isexpr(s, :(=)) && s.args[1] === b.block, x.model.args)]
            isempty(owned) && return x
            model = _sb_plan_copy(x.model)
            for b in owned
                _sb_population_grouped_hsgp!(model, b)
                hits[b.weights] += 1
            end
            return _sb_slic(model, deepcopy(x.data), x.mod, x.observations)
        end
        x isa Expr || return x
        Expr(x.head, map(rewrite, x.args)...)
    end
    out = rewrite(body)
    missing_blocks = [w for (w, n) in hits if n == 0]
    isempty(missing_blocks) || error(
        "population_model: member grouped HSGP weights $(sort!(missing_blocks)) have ",
        "no member submodel in the emitted body")
    out
end

# A record member's own random-effect block: its declaration in the member's
# native submodel returns `0.0 *` its effects, as a parent block's does.
function _sb_population_member_ranef(body::Expr, blocks, mod::Module)
    isempty(blocks) && return body
    hits = Dict(b.z => 0 for b in blocks)
    function rewrite(x)
        if x isa StanBlocks.SlicModel
            owned = [b for b in blocks if any(s -> Meta.isexpr(s, :call, 3) &&
                         s.args[1] === :~ && _sb_plan_lhs_name(s.args[2]) === b.binding,
                         x.model.args)]
            isempty(owned) && return x
            model = _sb_plan_copy(x.model)
            for b in owned, stmt in model.args
                Meta.isexpr(stmt, :call, 3) && stmt.args[1] === :~ &&
                    _sb_plan_lhs_name(stmt.args[2]) === b.binding || continue
                rhs = stmt.args[3]
                base = _sb_population_submodel(rhs.args[1], x.mod, b)
                rhs.args[1] = _sb_population_ranef(base, something(b.family, :member))
                hits[b.z] += 1
            end
            return _sb_slic(model, deepcopy(x.data), x.mod, x.observations)
        end
        x isa Expr || return x
        Expr(x.head, map(rewrite, x.args)...)
    end
    out = rewrite(body)
    missing_blocks = [z for (z, n) in hits if n == 0]
    isempty(missing_blocks) || error(
        "population_model: member random-effect draws $(sort!(missing_blocks)) have no ",
        "member submodel declaration in the emitted body")
    out
end

# A caller-module body names BRM's submodels through a `GlobalRef` (StanBlocks
# embeds it like the name; a resample re-emission spells its blocks that way).
function _sb_population_submodel(head::GlobalRef, _mod::Module, block)
    value = isdefined(head.mod, head.name) ? getfield(head.mod, head.name) : nothing
    value isa StanBlocks.SlicModel || error(
        "population_model: block `$(block.binding)` is emitted by `$head`, which ",
        "does not resolve to a SLIC submodel")
    value
end

function _sb_population_grouped_hsgp!(body::Expr, b)
    at = findall(s -> Meta.isexpr(s, :(=)) && s.args[1] === b.block, body.args)
    length(at) == 1 || error(
        "population_model: grouped HSGP weights `$(b.block)` are assigned ",
        "$(length(at)) times in the emitted body; expected exactly once")
    stmt = body.args[only(at)]
    stmt.args[2] = _sb_population_zero(stmt.args[2])
    isempty(b.hypers) && return nothing
    calls = findall(s -> Meta.isexpr(s, :call, 3) && s.args[1] === :~ &&
                         _sb_plan_lhs_name(s.args[2]) === b.term, body.args)
    length(calls) == 1 || error(
        "population_model: grouped HSGP term `$(b.term)` is declared ",
        "$(length(calls)) times in the emitted body; expected exactly once")
    rhs = body.args[only(calls)].args[3]
    callee = rhs.args[1]
    callee isa StanBlocks.SlicModel || error(
        "population_model: grouped HSGP term `$(b.term)` predicts its ",
        "hyperparameters per level, but its declaration calls `$(repr(callee))`, ",
        "not a submodel value")
    model = _sb_plan_copy(callee.model)
    for h in b.hypers
        r = _sb_hyper_names(h.hyper).r
        hits = Ref(0)
        rewrite(x) = x isa Expr ?
            (Meta.isexpr(x, :(=)) && x.args[1] === r ?
                (hits[] += 1; Expr(:(=), r, _sb_population_zero(x.args[2]))) :
                Expr(x.head, map(rewrite, x.args)...)) : x
        model = rewrite(model)
        hits[] == 1 || error(
            "population_model: grouped HSGP term `$(b.term)` assigns its ",
            "$(h.hyper) level effects `$r` $(hits[]) times; expected exactly once")
    end
    rhs.args[1] = _sb_slic(model, deepcopy(callee.data), callee.mod,
                                       callee.observations)
    nothing
end

"""
    population_model(sb::SBBRMI; groups) -> SBBRMI

The population program of `sb`: the same model, in which every random-effect
block of the grouping factors `groups` (a symbol or a collection of them)
contributes exactly zero.

Every coordinate stays where the fitted program put it, so the population
program has the fitted program's `param_unc_names` and the fitted draws evaluate
on it unchanged. Its generated quantities — predictive draws, unobserved and
held-out responses, prior-program outputs — are the population-level
predictions of the selected factors:

```julia
pop = population_model(sb; groups = :subject)
model = stan_instantiate(pop).model                  # BridgeStan model
BridgeStan.param_unc_names(model) == unc             # the fitted coordinates
BridgeStan.param_constrain(model, draw; include_tp = true, include_gq = true,
                           rng = BridgeStan.StanRNG(model, seed))
```

[`brm_descriptor`](@ref)`(pop)` mounts it like any other model, so
`brm_execute(d, :predict; draws, seed)` reads the same draws.

# Grouped HSGPs

A grouped HSGP, `hsgp(x...; by = g)`, is selected by its `by=` column, though
[`ranef_blocks`](@ref) does not list it: its levels × basis weights read
`0.0 *` their standardized draws, so the term is zero on every row, and a
hyper-predictor's per-level effects (`log(sd(hsgp(x))) ~ 1 + (1 | g)`) read
zero too, so every level sits at the population amplitude or length scale.
This agrees with [`population_draws`](@ref), which zeroes the same
coordinates.

A record member's own grouped HSGP, `hsgp(x; by = entry.g)` in a component
repeated over records, is selected by the record field `g`, as
`reprocess(...; resample_groups = [:g])` selects it: every member's term is zero
on every row, sampled or generated. On a design naming a level a member was not
fitted on, take the population program of the resample replay,
`population_model(reprocess(sb, rows; resample_groups = [:g]); groups = :g)`.

# Exact total-coefficient blocks

A selected factor may carry exact total-coefficient blocks
([`total_effect_blocks`](@ref), requested with `total_groups`, e.g. `:auto`
for an independent Gaussian block). Each such predictor reads its block's population
mean `Z * (A * beta)` instead of the group totals — with group-level predictors
in the block (`TotalEffectBlock.group_columns`), each group's own mean
`Z * (A * (W[g,:] .* beta))` — where `beta` is the
population coefficient the program recovers conditionally in generated
quantities (`TotalEffectBlock.population`): one exact draw per evaluation, so
the location agrees in law with `population_draws(...; rng)`. The totals,
scales and deviations still report the fitted values.

That location is a generated quantity, so no likelihood can read it: a
population program with a selected total block holds out every observed
response (recorded in its `held_out`). Each response's likelihood leaves the
model block, while its predictive draw and pointwise log-likelihood stay in
generated quantities at the population location; the coordinates are still the
fitted program's. Its descriptor offers `:predict` and `:pointwise_loglik`, not
`:fit`.

# Compared with `population_draws`

[`population_draws`](@ref) zeroes the selected factors' coordinates in a draw
matrix. On a block the fitted program samples, the two agree: each family
returns an effect linear in its standardized draws (or, centered, the effect
itself), so zero draws and a zero return are the same evaluation; an exact total
block's location has the same law under both. They differ on a block the
program draws in GENERATED QUANTITIES (an unobserved or held-out response's
block, or every block of a prior program). That block has no coordinate for
`population_draws` to zero, so its quantities keep their re-drawn between-group
variation; here they read the population mean too. A factor whose every block
is generated, which `population_draws` refuses, is supported.

# What it reports

[`ranef_blocks`](@ref)`(pop)` reports each selected block with its fitted
family, coordinates and placement and `population = true`; `transport_draws`
and `reprocess` carry the population program like any other. Its Stan source
differs from the fitted program's (`0.0 * …` on the selected effects, the
population mean on selected totals), so its descriptor id does too.

# Refused

- A selected factor with a sum-to-zero block (`s2z_groups`).
- A factor that names no random-effect block and no grouped HSGP.
"""
function population_model(sb::SBBRMI; groups)
    selected = Set{Symbol}(groups isa Symbol ? (groups,) : groups)
    isempty(selected) && throw(ArgumentError(
        "population_model: `groups` names no grouping factor"))
    s2z = filter(b -> b.group in selected, s2z_effect_blocks(sb))
    isempty(s2z) || throw(ArgumentError(
        "population_model: S2Z block(s) of $(join(sort!(collect(Set(b.group for b in s2z))), ", ")) ",
        "need recovery-aware population projection, which is not implemented yet"))
    totals = filter(b -> b.group in selected, total_effect_blocks(sb))
    # A factor with a total block need not have an ordinary block as well, nor
    # one whose effects are a grouped HSGP's weights.
    total_factors = Set(b.group for b in totals)
    hsgp_blocks = filter(b -> b.group in selected, _grouped_hsgp_blocks(sb))
    plan = _ranef_plan(sb)
    member_blocks = filter(b -> b.group in selected, _member_grouped_hsgp_blocks(plan))
    member_ranef = filter(b -> b.group in selected, _member_ranef_blocks(plan))
    all_blocks = ranef_blocks(sb)
    blocks = vcat(_ranef_select(all_blocks, setdiff(selected, total_factors);
                                grouped_hsgp=vcat(hsgp_blocks, member_blocks, member_ranef)),
                  filter(b -> any(g -> _ranef_group_matches(b, g), total_factors), all_blocks))
    unique!(b -> b.binding, blocks)
    targets = Dict(b.binding => b for b in blocks if !b.population)

    body = _sb_plan_copy(sb.model.model)
    Meta.isexpr(body, :block) || error(
        "population_model: the emitted model body is not a statement block")
    rewritten = Set{Symbol}()
    for stmt in body.args
        Meta.isexpr(stmt, :call, 3) && stmt.args[1] === :~ || continue
        target = _sb_plan_lhs_name(stmt.args[2])
        block = get(targets, target, nothing)
        isnothing(block) && continue
        target in rewritten && error(
            "population_model: block `$target` is declared twice in the emitted body")
        rhs = stmt.args[3]
        Meta.isexpr(rhs, :call) || error(
            "population_model: block `$target` is not declared by a submodel call")
        base = _sb_population_submodel(rhs.args[1], sb.model.mod, block)
        rhs.args[1] = _sb_population_ranef(base, block.family)
        push!(rewritten, target)
    end
    unmatched = setdiff(Set(keys(targets)), rewritten)
    isempty(unmatched) || error(
        "population_model: random-effect block(s) $(join(sort!(collect(unmatched)), ", ")) ",
        "have no top-level declaration in the emitted body")
    for b in hsgp_blocks
        _sb_population_grouped_hsgp!(body, b)
    end
    body = _sb_population_member_hsgp(body, member_blocks)
    body = _sb_population_member_ranef(body, member_ranef, sb.model.mod)

    # The declaration's callee is now a value, so the block's family travels in
    # its binding record, which `ranef_blocks` and the descriptor roles read.
    bindings = copy(sb.bindings)
    for b in blocks
        old = get(bindings, b.binding, nothing)
        bindings[b.binding] = isnothing(old) ?
            (; role=:random_effect, logical=b.group, family=b.family, population=true) :
            merge(old, (; family=b.family, population=true))
    end
    rewritten_totals = filter(b -> get(sb.bindings[b.binding], :population, false) !== true, totals)
    for b in rewritten_totals
        _sb_population_total!(body, b)
        bindings[b.binding] = merge(bindings[b.binding], (; population=true))
    end
    model = _sb_slic(body, sb.data, sb.model.mod, sb.model.observations)
    pop = SBBRMI(sb.parent, model, sb.data, sb.preproc, copy(sb.held_out), bindings,
                 sb.source)
    isempty(rewritten_totals) && return pop
    _sb_mark_held_out(pop, _sb_held_out_inventory(pop).sources)
end
