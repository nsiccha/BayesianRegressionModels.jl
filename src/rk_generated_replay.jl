# The responses `brmi`'s data hold no column for, each as a response without
# values. Cell observations identify their missing data explicitly. For
# ambiguous top-level leaves, use the plan-shape classification shared with the
# Stan backend (`_rk_omitted_responses`).
#
# `omitted=true` declares them as the unobserved sites they are in the model
# (`_rk_declare_omitted_responses`). `omitted=false` declares them observed
# without values: the same model conditioned on them, whose layout holds every
# parameter they read (`rk_generated_replay`).
Base.@nospecializeinfer function _rk_omitted_response_columns(@nospecialize(brmi::BRMI);
        omitted::Bool=true)
    missing = Dict{Symbol,Any}()
    outputs = keys(_brm_kernel_output_reads(brmi))
    for (_, raw) in _brm_operation_entries(brmi)
        cell = _brm_prune_cell(raw)
        isnothing(cell) && continue
        scanned = _rk_scan_observed_params(cell.body, cell.params)
        for (param, arg) in zip(cell.params, cell.positionals)
            _rk_kernel_omitted_response(arg, outputs) || continue
            param in scanned || _sb_cell_param_observed(cell.body, param) || continue
            gathered = arg isa ExprColumn
            column = gathered ? first(getargs(arg)) : arg
            key = name(column)
            missing[key] = gathered ? _BRMAbsentResponse{Float64}(key, omitted) :
                _BRMAbsentResponse{Vector{Float64}}(key, omitted)
        end
    end
    # The role plan scans a model no backend resolved yet (`_brm_rk_role_plan`):
    # an optional prior whose address the model lacks is no statement of it.
    program = _brm_prepare_program(_brm_resolve_optional_priors(brmi))
    read = Set(dep for op in program.operations for dep in op.dependencies)
    for op in program.operations
        op.role === :parameter && !(op.name in read) || continue
        isempty(op.dependencies) && !_sb_plan_observation_only(brmi, op.name) && continue
        for key in _rk_omitted_responses(brmi)
            get!(missing, key, _BRMAbsentResponse{Float64}(key, omitted))
        end
        break
    end
    missing
end

# The replay target conditions on the responses the fit omitted, so RKPPL gives
# it other roles than the fit, and the declarations BRM states by role
# (`_rk_split_predictors`) differ between the two programs: the population
# coefficients of predictors that share a design are one joint block per role,
# and a shared `|ID|` block is the block of the margins the fit reads plus the
# completion of the others (`brm_group_effects_completion`). Every other
# declaration has one name in both and moves by it. A coordinate record names
# what a declaration holds, so these values move by their records: a population
# coefficient by its predictor and coefficient, a block by its ID and grouping.
_rk_draw_path(name::Symbol) = Tuple(Symbol.(split(string(name), '.')))
_rk_at_path(value, path) = foldl(getproperty, path; init=value)
function _rk_with_path(values::NamedTuple, path, value)
    name = first(path)
    field = length(path) == 1 ? value :
        _rk_with_path(get(values, name, (;)), Base.tail(path), value)
    merge(values, NamedTuple{(name,)}((field,)))
end

# Every declaration the program states, fitted or generated.
_rk_stated_records(rk) = _rk_select_records!(copy(_rk_once!(_rk_complete_records, rk.plan,
    rk.prepared.coordinates)); term_starts=false, adaptive=true)

function _rk_population_slots(rk)
    Dict((r.predictor, r.coefficient) =>
        (; path=_rk_draw_path(r.declaration), index=get(r, :index, ()))
        for r in _rk_stated_records(rk) if r.kind === :population)
end

# The target's population declarations that the fit states otherwise: each
# with the fit's declaration and index of every coefficient it holds.
function _rk_population_transfers(fit, target)
    from, to = _rk_population_slots(fit), _rk_population_slots(target)
    stated = Dict{Tuple,Vector{Any}}()
    for (address, slot) in to
        push!(get!(stated, slot.path, Any[]), (; slot.index, address))
    end
    transfers = Pair{Tuple,Vector{Any}}[]
    for (path, slots) in stated
        absent = [slot.address for slot in slots if !haskey(from, slot.address)]
        isempty(absent) || throw(ArgumentError("rk_generated_draws: the fit states no " *
            "population coefficient for $absent, which the replay's `$(join(path, '.'))` holds"))
        sources = [from[slot.address] for slot in slots]
        all(((slot, source),) -> source.path == path && source.index == slot.index,
            zip(slots, sources)) &&
            count(slot -> slot.path == path, values(from)) == length(slots) && continue
        dims = ntuple(d -> maximum(slot.index[d] for slot in slots), length(first(slots).index))
        length(slots) == prod(dims) || throw(ArgumentError("rk_generated_draws: some " *
            "coefficients of the replay's population block `$(join(path, '.'))` have no " *
            "address in the fit's program"))
        push!(transfers, path => Any[(; slot.index, source) for (slot, source) in zip(slots, sources)])
    end
    transfers
end

# The target's blocks that the fit states as a block of some margins and the
# completion of the others: where each of those margins stands in the target's
# block, in the order the fit states them.
function _rk_widened_groups(fit, target)
    stated = _rk_stated_records(fit)
    widened = Dict{Symbol,Any}()
    for full in _rk_stated_records(target)
        full.kind === :ranef || continue
        same(r) = r.group == full.group && r.id == full.id && r.bucket_kind == full.bucket_kind
        matches = filter(r -> r.kind === :ranef && same(r) &&
            !isdisjoint(r.margins, full.margins), stated)
        isempty(matches) && continue
        active = only(matches)
        active.margins == full.margins && continue
        completions = filter(r -> r.kind === :ranef_completion && same(r), stated)
        rest = isempty(completions) ? nothing : only(completions)
        rest !== nothing && length(active.margins) + length(rest.margins) == length(full.margins) &&
            issetequal((active.margins..., rest.margins...), full.margins) ||
            throw(ArgumentError("rk_generated_draws: the fit and its replay state the " *
                "`|$(full.id)|` block of `$(full.group)` over margins that neither holds whole " *
                "(fit: $(active.margins); replay: $(full.margins))"))
        at(margins) = [only(findall(==(m), full.margins)) for m in margins]
        widened[_rk_record_root(full.z)] = (; source=_rk_record_root(active.z),
            rest=_rk_record_root(rest.z), positions=at(active.margins),
            remaining=at(rest.margins), split=full.scales !== nothing)
    end
    # A block the replay itself completes takes the fit's completion by name.
    for partial in _rk_stated_records(target)
        partial.kind === :ranef_completion || continue
        any(r -> r.kind === :ranef_completion && r.group == partial.group &&
            r.id == partial.id && r.margins == partial.margins, stated) ||
            throw(ArgumentError("rk_generated_draws: the replay completes the " *
                "`|$(partial.id)|` block of `$(partial.group)` over other margins than the fit"))
    end
    widened
end

# The whole block of a fit's stated margins (`active`: their scales, correlation
# factor and standardized effects) and its completion (`rest`: the remaining
# margins' scales, the squared radius and direction of each of their rows of
# the factor, and their standardized effects).
#
# In the order the fit states them, the stated margins then the remaining ones,
# row `j` of the factor is `[sqrt(y) * u / norm(u), sqrt(1 - y)]`. The target's
# block has the margins in its own order.
function _rk_complete_group(active, rest, group)
    (; positions, remaining) = group
    a, m = length(positions), length(remaining)
    order = vcat(positions, remaining)
    K = a + m
    L = zeros(K, K)
    L[1:a, 1:a] = a == 1 ? ones(1, 1) : active.L
    for r in 1:m
        j = a + r
        u, y = rest[Symbol(:direction_, r)], rest[Symbol(:radius_, r)]
        L[j, 1:j-1] = (sqrt(y) / norm(u)) .* u
        L[j, j] = sqrt(1 - y)
    end
    z = hcat(active.z, rest.innovation)
    if !issorted(order)
        # Permuting the rows permutes the effects. Restore the positive
        # Cholesky diagonal by an orthogonal change of basis, without forming
        # a covariance or solving through a nearly singular fitted factor.
        factor = lq(L[invperm(order), :])
        signs = transpose(sign.(diag(factor.L)))
        L = Matrix(factor.L) .* signs
        z = (z * factor.Q') .* signs
    end
    scales(values, n) = haskey(values, :tau) ? values.tau :
        [values[Symbol(:tau_, i)] for i in 1:n]
    tau = zeros(K)
    tau[positions] .= scales(active, a)
    tau[remaining] .= scales(rest, m)
    stated = group.split ? (; (Symbol(:tau_, i) => tau[i] for i in 1:K)...) : (; tau)
    merge(stated, (; L, z))
end

_rk_replay_transfer(fit, target) = (; population=_rk_population_transfers(fit, target),
    groups=_rk_widened_groups(fit, target))

# A fitted draw with the fit's generated quantities (`values`, by authored
# name), with the target's declarations added where it states them otherwise.
function _rk_transferred(transfer, values::NamedTuple)
    moved = values
    for (path, slots) in transfer.population
        value = if isempty(first(slots).index)
            source = only(slots).source
            element = _rk_at_path(values, source.path)
            isempty(source.index) ? element : element[source.index...]
        else
            dims = ntuple(d -> maximum(slot.index[d] for slot in slots), length(first(slots).index))
            block = Array{Float64}(undef, dims)
            for slot in slots
                element = _rk_at_path(values, slot.source.path)
                block[slot.index...] = isempty(slot.source.index) ? element :
                    element[slot.source.index...]
            end
            block
        end
        moved = _rk_with_path(moved, path, value)
    end
    for (root, group) in transfer.groups
        moved = merge(moved, NamedTuple{(root,)}((_rk_complete_group(values[group.source],
            values[group.rest], group),)))
    end
    moved
end
