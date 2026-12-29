# Exact stationary cdar coordinate maps. The compiled model keeps its priors
# and innovations. The sampling frame holds level paths in the independent
# spatial basis of the emitted factor L, so each temporal chain remains scalar
# even when the observed groups are correlated. No matrix grows with time.

# Fitted row geometry, kept separately from the numerical map. The rows are
# used once to project other predictor columns onto a path's constant level;
# they never enter a gradient evaluation.
struct _CDARLevelTerm
    block::_CDARAdaptiveCenteringBlock
    group::Symbol
    row_groups::Vector{Int}
    row_steps::Vector{Int}
end

function _adaptive_cdar_level_term(block, group, groups, steps)
    group isa Symbol || throw(ArgumentError("cdar level coordinates need a named grouping"))
    length(groups) == length(steps) || throw(DimensionMismatch(
        "cdar group and step rows disagree for $(block.term)"))
    all(g -> 1 <= g <= block.n_groups, groups) || throw(ArgumentError(
        "cdar level coordinates require fitted group rows for $(block.term)"))
    all(t -> 1 <= t <= block.n_steps, steps) || throw(ArgumentError(
        "cdar level coordinates require fitted step rows for $(block.term)"))
    _CDARLevelTerm(block, group, collect(Int, groups), collect(Int, steps))
end

function _adaptive_cdar_level_terms(model, names, blocks)
    d = model isa BRMDescriptor ? model : brm_descriptor(model)
    _sb_on_own_rows(d, _adaptive_formula(d)) do formula
        _adaptive_cdar_level_terms(d, names, blocks, formula)
    end
end
function _adaptive_cdar_level_terms(d, names, blocks, formula)
    context = _brm_backend_context(formula)
    out = _CDARLevelTerm[]
    for block in blocks
        entry = only(e for e in _brm_term_coordinate_entries(formula, block.logical)
                     if e.term === block.term)
        prepared = _brm_prepare_term(entry.value, block.logical, context)
        st = prepared.state
        owner = brm_term_coordinates(d, block.logical, names;
            term=block.term, parameter=:innovations).output.declaration
        group_key, step_key = owner.keywords[:group_idx], owner.keywords[:step_idx]
        groups, steps = d.plan.data[group_key], d.plan.data[step_key]
        groups == st.group_idx && steps == st.step_idx || throw(ArgumentError(
            "cdar emitted rows disagree with its prepared geometry for $(block.term)"))
        push!(out, _adaptive_cdar_level_term(block, last(prepared.source), groups, steps))
    end
    out
end

function _rk_cdar_fitted_rows end
function _adaptive_cdar_level_terms(rk::RKBRMI, names, blocks)
    records = Dict(r.declaration => r for r in _rk_coordinate_records(rk) if r.kind === :cdar)
    out = _CDARLevelTerm[]
    for block in blocks
        r = records[block.term]
        g, t = _rk_cdar_fitted_rows(rk, r.rows)
        push!(out, _adaptive_cdar_level_term(block, r.group, g, t))
    end
    out
end

# Projection onto a group's constant level is just a mean. Count categories
# once instead of forming a row vector for each category. For a zero-start rw,
# the first reverse cumulative sum counts rows past step t (order 1), and the
# second sums their distances past t (order 2). Keep the walk's owner so the
# adaptive composition reads its innovations in the model frame.
function _adaptive_cdar_group_means(groups, P, numeric, categorical, walks)
    factors = [Tuple{Int,Float64,Int}[] for _ in 1:1, _ in 1:P]
    increments = [Tuple{Any,Int,Float64}[] for _ in 1:1, _ in 1:P]
    members = [Int[] for _ in 1:P]
    for (i, p) in enumerate(groups)
        push!(members[p], i)
    end
    for (p, rows) in enumerate(members)
        n = length(rows)
        n == 0 && continue
        for col in numeric
            weight = sum(col.values[i] for i in rows) / n
            iszero(weight) || push!(factors[1, p], (col.coordinate, weight, 0))
        end
        for cat in categorical
            counts = Dict{Int,Int}()
            for i in rows
                code = cat.codes[i]
                j = 1 <= code <= length(cat.coordinates) ? cat.coordinates[code] : 0
                iszero(j) || (counts[j] = get(counts, j, 0) + 1)
            end
            for (j, count) in counts
                push!(factors[1, p], (j, count / n, 0))
            end
        end
        for walk in walks
            counts = Dict{Int,Int}()
            for i in rows
                step = walk.time_idx[i]
                counts[step] = get(counts, step, 0) + 1
            end
            if walk.sum_to_zero
                for (t, count) in counts
                    push!(factors[1, p], (walk.path[t], count / n, walk.sigma))
                end
            elseif !isnothing(walk.block)
                past = distance = 0
                for t in (maximum(keys(counts)) - 1):-1:1
                    past += get(counts, t + 1, 0)
                    distance += past
                    weight = (walk.order == 1 ? past : distance) / n
                    push!(increments[1, p], (walk.block, t, weight))
                end
            end
        end
    end
    _AdaptiveProjectedEntries([Symbol("#cdar_level")], factors, increments)
end

function _adaptive_cdar_projection_inputs(brmi, context, term::_CDARLevelTerm,
        walks, coordinate, categorical; names=popcoefnames(brmi, term.block.logical))
    formula = _adaptive_formula(brmi)
    formula === brmi || (context = _brm_backend_context(formula))
    n = length(term.row_groups)
    # The walk's grouping column is on the predictor's rows, which sizes an
    # intercept-only predictor that no observed response reads directly.
    numeric = _adaptive_numeric_columns(formula, context, term.block.logical, n, coordinate;
                                        row_source=term.group)
    cats = filter(c -> length(c.codes) == n, categorical)
    # A population coefficient missing from the level would leave the ridge
    # between it and the walk's level that this frame exists to remove.
    read = Set{Int}(c.coordinate for c in numeric)
    foreach(c -> union!(read, filter(!iszero, c.coordinates)), cats)
    unread = [l for l in names
              if (j = coordinate(l); j != 0 && !(j in read))]
    isempty(unread) || throw(ArgumentError(
        "cdar level coordinates cannot project the population coefficient(s) " *
        join(string.(unread), ", ") * " of `$(term.block.logical)` onto the groups " *
        "of the walk `$(term.block.term)`. Pass `cdar_coordinates = :innovations` " *
        "to adapt the walk's innovations as cells instead."))
    ws = filter(w -> w.predictor === term.block.logical && length(w.time_idx) == n, walks)
    (; groups=term.row_groups, n_groups=term.block.n_groups, numeric, categorical=cats, walks=ws)
end

function _adaptive_cdar_columns(model, names, terms, walks)
    d = model isa BRMDescriptor ? model : brm_descriptor(model)
    fitted = _adaptive_formula(d)
    _sb_on_own_rows(d, fitted) do formula
        context = _brm_backend_context(formula)
        [_adaptive_cdar_projection_inputs(formula, context, term, walks,
            label -> _adaptive_population_coordinate(d, term.block.logical, label, names),
            _adaptive_categorical_columns(d, term.block.logical, names);
            names=popcoefnames(fitted, term.block.logical)) for term in terms]
    end
end

function _adaptive_cdar_columns(rk::RKBRMI, names, terms, walks)
    (; pos, transforms) = _rk_adaptive_layout(rk, names)
    columns, records = rk.plan.columns, _rk_coordinate_records(rk)
    population = _rk_adaptive_population(rk, pos, transforms; records)
    replayed = _rk_is_replay(rk)
    _rk_on_own_rows(rk) do brmi
        context = _brm_backend_context(brmi)
        [_adaptive_cdar_projection_inputs(brmi, context, term, walks,
            label -> get(population, (term.block.logical, label), 0),
            _rk_adaptive_categorical_columns(columns, records, term.block.logical, pos, transforms);
            names=_rk_adaptive_population_names(replayed, brmi, term.block.logical, population))
            for term in terms]
    end
end

# As `popcoefnames`. A replay's rows can lack a fitted level, or be too few to fit
# a column's scale again, so there the fit's coordinates name the coefficients.
_rk_adaptive_population_names(replayed, brmi, predictor, population) =
    replayed ? sort!([label for (p, label) in keys(population) if p === predictor]) :
    popcoefnames(brmi, predictor)

@inline function _adaptive_cdar_rho(block::_CDARAdaptiveCenteringBlock, x)
    iszero(block.rho) ? block.rho_lower :
        _adaptive_constrain(x[block.rho], block.rho_lower, block.rho_upper)
end

# Compute log(sqrt(1-rho^2)) without subtracting rho^2 from 1. In particular,
# a finite logit must not lose the innovation scale when logistic rounds to 1.
@inline function _adaptive_cdar_log_complement(block::_CDARAdaptiveCenteringBlock, x)
    rho = _adaptive_cdar_rho(block, x)
    log1m = if iszero(block.rho)
        log1p(-rho)
    else
        last(_adaptive_car_log_shares(x[block.rho], block.rho_lower, block.rho_upper))
    end
    (log1p(rho) + log1m) / 2
end

# The scale coordinate is shifted by log(sqrt(1-rho^2)). For the usual
# <lower=0> marginal SD this is exactly log(innovation SD). Keeping the shift
# in the compiler's unconstrained coordinate also admits its other bounds:
# it remains a bijection of R, and its triangular determinant is one. A known
# marginal SD has no coordinate to shift.
@inline function _adaptive_cdar_frame_scales(block::_CDARAdaptiveCenteringBlock, x)
    h = _adaptive_cdar_log_complement(block, x)
    ls = iszero(block.sigma) ? log(block.sigma_lower) :
        _adaptive_log_constrain(x[block.sigma] - h,
                               block.sigma_lower, block.sigma_upper)
    ls, ls + h
end

# H sends the first basis vector to the normalized all-ones vector, is its
# own inverse, and has |det H| = 1. Thus the first coordinate is the common
# effect and the remaining coordinates are contrasts, with every prior
# degree of freedom retained. The source and destination may alias.
function _adaptive_cdar_reflect!(y, x, indices::AbstractVector{<:Integer})
    n = length(indices)
    n > 0 || throw(ArgumentError("a cdar common-effect block cannot be empty"))
    _adaptive_cdar_reflect!(y, x, indices, fill(inv(sqrt(Float64(n))), n))
end

# Student-t effects have one Gaussian scale mixture per group. The physical
# mean is therefore the projection of z onto sqrt(w), rather than onto ones.
# Normalizing after subtracting the largest log weight avoids an overflowing
# intermediate norm. Return the unit direction and the log RMS of sqrt(w).
# The orthogonal reflection alone has determinant of magnitude one.
function _adaptive_cdar_common_direction(block::AbstractAdaptiveCenteringBlock, x)
    G = block.ranef.n_groups
    root = sqrt(Float64(G))
    if !(block isa R2D2AdaptiveCenteringBlock && !isempty(block.mixing))
        return fill(inv(root), G), zero(eltype(x))
    end
    logweights = [_adaptive_log_mixing(x, block, g) for g in 1:G]
    shift = maximum(logweights)
    weights = exp.(logweights .- shift)
    normweight = sqrt(sum(abs2, weights))
    weights ./ normweight, shift + log(normweight) - log(root)
end

# The signed Householder Q = vv'/(1+u[1]) - I, v=e1+u, maps e1 to u.
# Choosing the plus sign keeps its denominator away from zero even when one
# group's mixture weight dominates. Q is symmetric and orthogonal.
function _adaptive_cdar_reflect!(y, x, indices::AbstractVector{<:Integer}, u,
                                 head_scale=1)
    length(indices) == length(u) || throw(DimensionMismatch())
    isempty(indices) && throw(ArgumentError("a cdar common-effect block cannot be empty"))
    head = head_scale * x[first(indices)]
    dot_v = head
    for (g, j) in enumerate(indices)
        dot_v += u[g] * (g == 1 ? head : x[j])
    end
    k = dot_v / (1 + first(u))
    for (g, j) in enumerate(indices)
        y[j] = k * u[g] - x[j]
    end
    y[first(indices)] = k * (1 + first(u)) - head
    y
end

# Maps for a whole random-effect block, including correlated coefficients,
# known/derived scales, mixtures, and an originally centred emission. Store
# the reflected head times the RMS, i.e. sum(sqrt(w[g])*z[g])/sqrt(G).
# This lets every chain read the physical mean without rescanning the
# mixtures. Only the K heads change scale. Contrasts remain standardized.
function _adaptive_cdar_common_to_model!(y, x, block::AbstractAdaptiveCenteringBlock)
    u, log_rms = _adaptive_cdar_common_direction(block, x)
    inverse_rms = exp(-log_rms)
    jac = -block.ranef.n_terms * log_rms
    for k in axes(block.effects, 1)
        _adaptive_cdar_reflect!(y, x, view(block.effects, k, :), u, inverse_rms)
    end
    block.target_c == 0 && return jac
    C = _adaptive_block_cholesky(x, block)
    G = block.ranef.n_groups
    z = similar(x, block.ranef.n_terms)
    for g in 1:G
        for k in eachindex(z)
            z[k] = y[block.effects[k, g]]
        end
        lm = _adaptive_log_mixing(x, block, g)
        for k in eachindex(z)
            value = zero(eltype(x))
            for j in 1:k
                value += C[k, j] * z[j]
            end
            y[block.effects[k, g]] = exp(lm) * value
            jac += log(C[k, k]) + lm
        end
    end
    jac
end

function _adaptive_cdar_common_from_model!(y, x, block::AbstractAdaptiveCenteringBlock)
    u, log_rms = _adaptive_cdar_common_direction(block, x)
    jac = block.ranef.n_terms * log_rms
    if block.target_c == 0
        for k in axes(block.effects, 1)
            _adaptive_cdar_reflect!(y, x, view(block.effects, k, :), u)
        end
    else
        C = _adaptive_block_cholesky(x, block)
        for g in axes(block.effects, 2)
            lm = _adaptive_log_mixing(x, block, g)
            values = LowerTriangular(C) \ (x[block.effects[:, g]] .* exp(-lm))
            for k in eachindex(values)
                y[block.effects[k, g]] = values[k]
                jac -= log(C[k, k]) + lm
            end
        end
        for k in axes(block.effects, 1)
            _adaptive_cdar_reflect!(y, y, view(block.effects, k, :), u)
        end
    end
    rms = exp(log_rms)
    for k in axes(block.effects, 1)
        y[block.effects[k, 1]] *= rms
    end
    jac
end

# Physical mean of coefficient k over the original groups, read entirely
# from hyperparameters and the K untouched common coordinates in the frame.
function _adaptive_cdar_common_mean(block::AbstractAdaptiveCenteringBlock, x, k::Int)
    G = block.ranef.n_groups
    logscale = log(sqrt(Float64(G))) - log(G)
    C = _adaptive_block_cholesky(x, block)
    value = zero(eltype(x))
    for j in 1:k
        value += C[k, j] * x[block.effects[j, 1]]
    end
    exp(logscale) * value
end

# `offset[p]` is in the independent spatial basis: L \ predictor_level for
# a correlated term, predictor_level for an independent one. These routines
# only write the walk's owned coordinates and return their log-Jacobian.
# Omit the offset for paths already expressed as deviations from that level.
function _adaptive_cdar_level_to_innovations!(y, x,
        block::_CDARAdaptiveCenteringBlock, offset=nothing)
    P, W = block.n_groups, block.n_steps
    isnothing(offset) || length(offset) == P ||
        throw(DimensionMismatch("one cdar offset per path required"))
    ls, lq = _adaptive_cdar_frame_scales(block, x)
    rho = _adaptive_cdar_rho(block, x)
    for p in 1:P
        m = isnothing(offset) ? zero(eltype(x)) : offset[p]
        j = block.effects[p]
        prev = x[j] - m
        y[j] = prev * exp(-ls)
        for t in 2:W
            j = block.effects[p + (t - 1) * P]
            cur = x[j] - m
            y[j] = (cur - rho * prev) * exp(-lq)
            prev = cur
        end
    end
    iszero(block.sigma) ||
        (y[block.sigma] = x[block.sigma] - _adaptive_cdar_log_complement(block, x))
    -P * (ls + (W - 1) * lq)
end

function _adaptive_cdar_innovations_to_level!(y, x,
        block::_CDARAdaptiveCenteringBlock, offset=nothing)
    P, W = block.n_groups, block.n_steps
    isnothing(offset) || length(offset) == P ||
        throw(DimensionMismatch("one cdar offset per path required"))
    h = _adaptive_cdar_log_complement(block, x)
    ls = iszero(block.sigma) ? log(block.sigma_lower) :
        _adaptive_log_constrain(x[block.sigma], block.sigma_lower, block.sigma_upper)
    lq = ls + h
    rho = _adaptive_cdar_rho(block, x)
    for p in 1:P
        m = isnothing(offset) ? zero(eltype(x)) : offset[p]
        j = block.effects[p]
        prev = exp(ls) * x[j]
        y[j] = m + prev
        for t in 2:W
            j = block.effects[p + (t - 1) * P]
            prev = rho * prev + exp(lq) * x[j]
            y[j] = m + prev
        end
    end
    iszero(block.sigma) || (y[block.sigma] = x[block.sigma] + h)
    P * (ls + (W - 1) * lq)
end

# A path's offset, expressed in the independent spatial basis. Each column
# multiplies either a coordinate (optionally scaled by exp(x[scale])) or the
# physical common mean of one random-effect coefficient. Known spatial
# correlation is applied once to these weights at construction, not per step.
struct _CDARFixedLocation
    coordinates::Vector{Int}
    scales::Vector{Int}
    # Store each group's nonzeros contiguously for the scalar chain accessor.
    weights::Transpose{Float64,SparseMatrixCSC{Float64,Int}}
    common_blocks::Vector{Int}
    common_terms::Vector{Int}
    common_weights::Matrix{Float64}
end

_CDARFixedLocation(coordinates, scales, weights::Matrix{Float64}, blocks, terms, common) =
    _CDARFixedLocation(coordinates, scales, transpose(sparse(transpose(weights))),
                       blocks, terms, common)

struct _CDARFixedFrame{C}
    paths::Vector{_CDARAdaptiveCenteringBlock}
    commons::C
    locations::Vector{_CDARFixedLocation}
    function _CDARFixedFrame(paths, commons::C, locations) where {C<:Tuple}
        length(paths) == length(locations) || throw(DimensionMismatch(
            "one cdar location is required for every path"))
        written = Int[]
        for (block, location) in zip(paths, locations)
            append!(written, block.effects)
            iszero(block.sigma) || push!(written, block.sigma)
            length(location.coordinates) == length(location.scales) ||
                throw(DimensionMismatch("cdar location coordinates and scales disagree"))
            size(location.weights) == (block.n_groups, length(location.coordinates)) ||
                throw(DimensionMismatch("cdar location weights have the wrong shape"))
            length(location.common_blocks) == length(location.common_terms) ||
                throw(DimensionMismatch("cdar common block and term indices disagree"))
            size(location.common_weights) == (block.n_groups, length(location.common_blocks)) ||
                throw(DimensionMismatch("cdar common weights have the wrong shape"))
            for (b, k) in zip(location.common_blocks, location.common_terms)
                1 <= b <= length(commons) && 1 <= k <= commons[b].ranef.n_terms ||
                    throw(ArgumentError("cdar location names an absent common coefficient"))
            end
        end
        for block in commons
            append!(written, vec(block.effects))
        end
        allunique(written) || throw(ArgumentError("cdar fixed maps write overlapping coordinates"))
        new{C}(collect(_CDARAdaptiveCenteringBlock, paths), commons,
               collect(_CDARFixedLocation, locations))
    end
end

function _adaptive_cdar_projected_value(x, location::_CDARFixedLocation, p::Int)
    by_group = parent(location.weights)
    value = zero(eltype(x))
    for i in nzrange(by_group, p)
        k = rowvals(by_group)[i]
        term = x[location.coordinates[k]]
        s = location.scales[k]
        s == 0 || (term *= exp(x[s]))
        value += nonzeros(by_group)[i] * term
    end
    value
end

# The adaptive chains own the baseline. Pass only deviations across the
# stage boundary, so neither direction has to undo a rounded addition.
function _adaptive_cdar_fixed_to_model!(y, x, frame::_CDARFixedFrame)
    copyto!(y, x)
    jac = zero(eltype(x))
    for block in frame.paths
        jac += _adaptive_cdar_level_to_innovations!(y, x, block)
    end
    # A group's derived scale may read a path's decoded marginal SD.
    for block in frame.commons
        jac += _adaptive_cdar_common_to_model!(y, y, block)
    end
    jac
end

function _adaptive_cdar_fixed_from_model!(y, x, frame::_CDARFixedFrame)
    copyto!(y, x)
    jac = zero(eltype(x))
    for block in frame.commons
        jac += _adaptive_cdar_common_from_model!(y, x, block)
    end
    for block in frame.paths
        jac += _adaptive_cdar_innovations_to_level!(y, x, block)
    end
    jac
end

# Keep the projector's sparse support. In particular a separate categorical
# coefficient per group needs one entry per group. Sorting the keys gives
# each chain a deterministic summation order.
function _adaptive_cdar_projection_weights(projection)
    P = size(projection.factors, 2)
    groups, keys_, values = Int[], Tuple{Int,Int}[], Float64[]
    for p in 1:P
        for (j, weight, scale) in projection.factors[1, p]
            push!(groups, p)
            push!(keys_, (j, scale))
            push!(values, weight)
        end
        for (block, step, weight) in projection.walks[1, p]
            push!(groups, p)
            push!(keys_, (block.effects[1, step], only(block.log_scales)))
            push!(values, weight)
        end
    end
    columns = sort!(unique(keys_))
    indices = Dict(key => i for (i, key) in enumerate(columns))
    rows = Int[indices[key] for key in keys_]
    columns, transpose(sparse(rows, groups, values, length(columns), P))
end

# A fixed spatial factor couples observed groups. The independent temporal
# chains see its inverse applied to both parts of the offset.
function _adaptive_cdar_spatial_weights(weights, n_common, factor)
    common = ones(size(weights, 1), n_common)
    isnothing(factor) && return weights, common
    L = LowerTriangular(factor)
    L \ Matrix(weights), L \ common
end

function _adaptive_cdar_project(model, inputs)
    (; groups, n_groups, numeric, categorical, walks, n_common, factor) = inputs
    projection = _adaptive_cdar_group_means(groups, n_groups, numeric, categorical, walks)
    columns, weights = _adaptive_cdar_projection_weights(projection)
    projected, common = _adaptive_cdar_spatial_weights(weights, n_common, factor)
    columns, projected, common
end

# Resolve one fixed frame from the same metadata used by the existing cell
# wrapper. Common coordinates are chosen structurally: an intercept margin of
# a predictor that owns a path. No fitted draws or observation-count cutoff
# enter this choice. Correlated coefficients retain the whole common vector.
function _adaptive_cdar_fixed_frame(model, names, paths, blocks;
        walks=_AdaptiveWalkTerm[])
    terms = _adaptive_cdar_level_terms(model, names, paths)
    columns = _adaptive_cdar_columns(model, names, terms, walks)
    # RK cdar paths come from the main program. A record member can use the
    # same predictor name, but its intercept contributes to a different mean.
    margins = model isa RKBRMI ? _rk_adaptive_scope_margins(model) :
        _adaptive_cell_margins(model, names)
    predictors = Set(b.logical for b in paths)
    commons = Tuple(b for b in blocks if any(m -> m.predictor in predictors &&
        m.coefficient === :Intercept, get(margins, b.ranef.binding, ())))
    locations = _CDARFixedLocation[]
    for (term, inputs) in zip(terms, columns)
        common_blocks, common_terms = Int[], Int[]
        for (bi, block) in enumerate(commons), (k, m) in
                enumerate(margins[block.ranef.binding])
            m.predictor === term.block.logical && m.coefficient === :Intercept || continue
            push!(common_blocks, bi)
            push!(common_terms, k)
        end
        keys_, weights, common_weights = _adaptive_cdar_project(model,
            (; inputs..., n_common=length(common_blocks), factor=term.block.factor))
        push!(locations, _CDARFixedLocation(first.(keys_), last.(keys_), weights,
            common_blocks, common_terms, common_weights))
    end
    _CDARFixedFrame(paths, commons, locations)
end

# Independently owned data for the public frame and the fixed definition
# in a checkpoint. The numerical map reads no fitted rows, only their resolved
# projection weights belong here. Derived-scale atoms include their bounds,
# simplex coordinates and coefficients through the existing cell description.
function _adaptive_cdar_frame_definition(frame::_CDARFixedFrame)
    paths = [(; predictor=b.logical, term=b.term, groups=b.n_groups,
        steps=b.n_steps, effects=copy(b.effects),
        sigma=(; coordinate=b.sigma, lower=b.sigma_lower, upper=b.sigma_upper),
        rho=(; coordinate=b.rho, lower=b.rho_lower, upper=b.rho_upper),
        factor=isnothing(b.factor) ? nothing : copy(b.factor)) for b in frame.paths]
    commons = map(frame.commons) do b
        r = b.ranef
        (; binding=r.binding, family=r.family, group=r.group, id=r.id, by=r.by,
            levels=[_adaptive_cell_level(v) for v in r.levels],
            terms=r.n_terms, groups=r.n_groups, target=b.target_c,
            effects=copy(b.effects), scales=_adaptive_cell_log_scales(b),
            cholesky_free=copy(b.cholesky_free),
            cholesky_known=b isa R2D2AdaptiveCenteringBlock ?
                copy(b.cholesky_known) : zeros(0, 0),
            mixing=_adaptive_cell_mixing(b))
    end
    locations = [(; coordinates=copy(l.coordinates), scales=copy(l.scales),
        weights=copy(l.weights), common_blocks=copy(l.common_blocks),
        common_terms=copy(l.common_terms), common_weights=copy(l.common_weights))
        for l in frame.locations]
    (; paths, commons, locations)
end

# The fixed map emits standardized contrasts even for centred effects. Their
# adaptive block targets zero centredness and keeps the coefficient correlation.
# The fixed rotation and common-coordinate scale own the original mixtures.
function _adaptive_cdar_contrast_block(block::AbstractAdaptiveCenteringBlock)
    r = block.ranef
    r.n_groups > 1 || return nothing
    labels = [(:contrast, i) for i in 1:(r.n_groups - 1)]
    ranef = RanefBlock(r.binding, r.family, r.group, r.id, r.by, labels,
        r.n_terms, r.n_groups - 1, r.z, true, r.generated, r.population)
    effects = copy(block.effects[:, 2:end])
    if block isa AdaptiveCenteringBlock
        return AdaptiveCenteringBlock(ranef, 0.0, effects,
            copy(block.cholesky_free), copy(block.log_scales))
    end
    R2D2AdaptiveCenteringBlock(ranef, 0.0, effects, copy(block.cholesky_free),
        deepcopy(block.scales); cholesky_known=copy(block.cholesky_known))
end

# Accessors for other adaptive cells must see marginal scale coordinates,
# although the sampling frame stores their shifted innovation coordinates.
# This read-only view decodes a requested scale without copying the complete
# position for every cell. All effect coordinates retain their input meaning.
struct _CDARMarginalCoordinates{T,V<:AbstractVector{T}} <: AbstractVector{T}
    values::V
    paths::Vector{_CDARAdaptiveCenteringBlock}
end
Base.size(x::_CDARMarginalCoordinates) = size(x.values)
Base.IndexStyle(::Type{<:_CDARMarginalCoordinates}) = IndexLinear()
function Base.getindex(x::_CDARMarginalCoordinates, i::Int)
    value = x.values[i]
    for path in x.paths
        if i == path.sigma
            return value - _adaptive_cdar_log_complement(path, x.values)
        end
    end
    value
end

# One path group's location. Chain accessors need one scalar, so avoid forming
# every spatial group's location again for each independent temporal chain.
function _adaptive_cdar_fixed_location(x, location::_CDARFixedLocation, commons,
        p::Int)
    value = _adaptive_cdar_projected_value(x, location, p)
    for k in eachindex(location.common_blocks)
        term = _adaptive_cdar_common_mean(commons[location.common_blocks[k]],
                                          x, location.common_terms[k])
        value += location.common_weights[p, k] * term
    end
    value
end

# The Markov-chain contract permits only untouched input coordinates. This is
# a structural check, before sampling: a projected rw contribution, for
# example, cannot be read as if its adaptive source were its compiled value.
function _adaptive_cdar_chain_dependencies(frame::_CDARFixedFrame)
    reads = BitSet()
    for path in frame.paths
        path.sigma == 0 || push!(reads, path.sigma)
        path.rho == 0 || push!(reads, path.rho)
    end
    for location in frame.locations
        union!(reads, location.coordinates)
        union!(reads, filter(!iszero, location.scales))
        for bi in location.common_blocks
            block = frame.commons[bi]
            union!(reads, block.effects[:, 1])
            union!(reads, block.cholesky_free)
            for scale in _adaptive_cell_log_scales(block)
                for atoms in (scale.linear, scale.unit, scale.bounded), atom in atoms
                    push!(reads, atom.coordinate)
                end
                for atom in scale.simplex
                    union!(reads, atom.coordinates)
                end
            end
        end
    end
    reads
end

function _adaptive_cdar_check_chain_dependencies(frame::_CDARFixedFrame, pair_indices)
    writes = BitSet(pair_indices)
    for path in frame.paths
        union!(writes, path.effects)
    end
    conflicts = intersect(writes, _adaptive_cdar_chain_dependencies(frame))
    isempty(conflicts) || throw(ArgumentError(
        "cdar chain locations or scales read coordinates rewritten by adaptive cells: " *
        join(conflicts, ", ") * ". The chain accessor contract requires untouched " *
        "coordinates; these contributions need an ordered adaptive dependency map."))
    nothing
end

# The native wrapper and public description use the same path order and starts.
_adaptive_cdar_state_count(frame) =
    sum(b.n_groups * b.n_steps for b in frame.paths; init=0)
_adaptive_cdar_pairs_first(frame, indices) =
    !isdisjoint(_adaptive_cdar_chain_dependencies(frame), indices)

function _adaptive_cdar_chains(frame::_CDARFixedFrame, pair_indices=Int[];
        centeredness=nothing)
    _adaptive_cdar_check_chain_dependencies(frame, pair_indices)
    count = _adaptive_cdar_state_count(frame)
    isnothing(centeredness) || length(centeredness) == count ||
        throw(DimensionMismatch("one centeredness value is required per cdar state"))
    first_control = 1
    map([(b, p) for (b, block) in enumerate(frame.paths)
                          for p in 1:block.n_groups]) do (b, p)
        block = frame.paths[b]
        states = block.effects[p:block.n_groups:end]
        c = isnothing(centeredness) ? ones(block.n_steps) :
            centeredness[first_control:(first_control + block.n_steps - 1)]
        phi = isnothing(centeredness) ? zeros(block.n_steps) : 1 .- c
        first_control += block.n_steps
        (; path=b, group=p, states, phi, c)
    end
end

# Pair controls precede all chain controls, even when the chains run first.
function _adaptive_cdar_controls(centeredness, npairs, nstates)
    (isnothing(centeredness) || centeredness === :midpoint) && return nothing, nothing
    controls = if centeredness isa Real
        fill(Float64(centeredness), npairs + nstates)
    elseif centeredness isa AbstractVector{<:Real}
        collect(Float64, centeredness)
    else
        throw(ArgumentError("centeredness must be a real in [0, 1], a vector, " *
                            "or :midpoint"))
    end
    if length(controls) != npairs + nstates
        iszero(nstates) && throw(DimensionMismatch(
            "expected one centering value per adaptive cell ($npairs total)"))
        throw(DimensionMismatch(
            "cdar level coordinates need $npairs pair controls and $nstates state controls; " *
            "common coordinates are untouched"))
    end
    all(c -> isfinite(c) && 0 <= c <= 1, controls) || throw(ArgumentError(
        "centeredness values must be finite and in [0, 1]"))
    controls[1:npairs], controls[(npairs + 1):end]
end

# Keep the existing cell machinery for every unaffected block. For a common
# block, the fixed map owns the original rotation and compiled centering;
# native pairs operate on its standardized contrasts. Their population
# intercept lies entirely in the untouched common direction.
function _adaptive_cdar_pair_blocks(ordinary, derived, locations, frame)
    replacements = IdDict(b => _adaptive_cdar_contrast_block(b) for b in frame.commons)
    converted = IdDict{Any,Any}()
    out_ordinary = AdaptiveCenteringBlock[]
    out_derived = R2D2AdaptiveCenteringBlock[]
    for (input, output) in ((ordinary, out_ordinary), (derived, out_derived))
        for b in input
            replacement = get(replacements, b, b)
            isnothing(replacement) && continue
            push!(output, replacement)
            if !haskey(replacements, b) && haskey(locations, b)
                loc = locations[b]
                # Existing scalar container reads should remain within the
                # unaffected family. Intercept descendants on this predictor
                # have their own common rotation, and joint parents already
                # obey the existing projection eligibility rules.
                if loc isa _AdaptiveRanefLocations && !isnothing(loc.containers)
                    any(c -> haskey(replacements, first(c)),
                        Iterators.flatten(loc.containers)) && throw(ArgumentError(
                        "a retained adaptive location reads a rotated cdar common block; " *
                        "its container projection must be expressed in the new frame"))
                end
                converted[b] = loc
            end
        end
    end
    out_ordinary, out_derived, converted
end
