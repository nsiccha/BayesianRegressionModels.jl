# Moved from src/nlme_joint_start.jl: the definitions that use StanBlocks.

function brm_nlme_joint_map(rk::RKBRMI, sb::SBBRMI; path,
        subject_group=nothing, nested_groups=NamedTuple(), shared_groups=(), unit_partition=:subjects, kwargs...)
    parent(rk) === parent(sb) || error(
        "brm_nlme_joint_map: build both backends from the same BRMI instance")
    view = brm_nlme_view(rk; subject_group, nested_groups, shared_groups, unit_partition)
    any(==(:subject_mixing), view.role) && _brm_nlme_error(
        "brm_nlme_joint_map: Student-t mixing coordinates are not natural " *
        "Gaussian subject effects")
    known = (:population, :scalar, :subject_scale, :subject_correlation,
        :subject_effect, :shared_latent)
    extra = [(view.coordinates[i], role) for (i, role) in enumerate(view.role)
        if role ∉ known]
    isempty(extra) || _brm_nlme_error(
        "brm_nlme_joint_map: coordinates $(extra) require validated values " *
        "outside theta, sigma, omega and eta")
    problem = stan_instantiate(sb; path, kwargs...)
    stan_model = problem.model
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan_model))
    # The start and the conditional problems treat the Stan subject coordinates
    # as standardized draws; a centered block samples the effects instead.
    isempty(transport.centered) || _brm_nlme_error(
        "brm_nlme_joint_map: centered Stan random-effect blocks " *
        "$(Tuple(b.binding for b in transport.centered)) sample the effects, not " *
        "the standardized subject draws this map fills; build the SBBRMI " *
        "without `centered_groups`")
    blocks = NamedTuple[]
    # An estimated family is a plain block or one stratum of a stratified
    # block, whose scales and factor the transport addresses by stratum label.
    # A family of fixed covariance (a non-centered completion's unit draws)
    # has neither; the transport moves its draws.
    for family in _brm_nlme_families(rk, view)
        if family.fixed !== nothing
            push!(blocks, (; family..., scales=BRMCoordinatePair[], scale_margins=Int[],
                factor=nothing))
            continue
        end
        record = family.record
        key = _brm_nlme_block_identity(record)
        stratum = isnothing(family.stratum) ? nothing : _brm_transport_level(
            _rk_grouping_levels(rk.plan.columns[record.by])[family.stratum])
        # The transport addresses a component call's block by the call's own
        # grouping, `|ID|` and margins under its path (`scope`).
        address = get(record, :call_block, (; record.group, record.id, record.margins))
        scope = get(record, :scope, ())
        scales = BRMCoordinatePair[]
        # A known margin's scale is data on both sides; only a sampled one pairs.
        held = _brm_nlme_held_sd(record)
        scale_margins = held === nothing ? collect(eachindex(record.margins)) :
            findall(isnothing, held)
        for k in scale_margins
            margin, call_margin = record.margins[k], address.margins[k]
            matches = [p for p in transport.pairs
                if p.address.kind === :ranef_scale &&
                   p.address.group === address.group && isequal(p.address.id, address.id) &&
                   isequal(get(p.address, :scope, ()), scope) &&
                   isequal(get(p.address, :stratum, nothing), stratum) &&
                   p.address.margin == call_margin]
            length(matches) == 1 || _brm_nlme_error(
                "brm_nlme_joint_map: random-effect scale for $key / $margin " *
                "has $(length(matches)) semantic Stan matches")
            push!(scales, only(matches))
        end
        factors = [f for f in transport.correlations
            if f.group === address.group && isequal(f.id, address.id) &&
               isequal(get(f, :scope, ()), scope) &&
               isequal(get(f, :stratum, nothing), stratum)]
        length(factors) == (isnothing(record.L) ? 0 : 1) || _brm_nlme_error(
            "brm_nlme_joint_map: correlation factor for $key is not paired")
        push!(blocks, (; family..., scales, scale_margins,
            factor=isempty(factors) ? nothing : only(factors)))
    end
    BRMNLMEJointMap(rk, sb, problem, stan_model, view, transport, blocks)
end

"""
    brm_nlme_joint_start(map::BRMNLMEJointMap;
        theta, sigma, omega, eta, subjects, shared_point=nothing)

Convert one NLME estimate into the *same model's* complete BridgeStan
`init_positions`. `theta` and `sigma` are the NLME model's unconstrained
vectors. For a flat model, `omega` is its natural-effect covariance matrix,
`eta[:, j]` is the natural effect of `subjects[j]`, and covariance between
independent blocks must be zero. For a nested model, `omega[f]` is one
covariance matrix per family and `eta[j]` is the compact effect vector for
`subjects[j]`. Subjects may be reordered, but every model level must occur
exactly once.
If the NLME model estimated shared latent coordinates, pass its complete `theta`
vector in the model's packed order, including those coordinates. For a fit that
held them fixed, pass the shorter population `theta` and the same full packed
`shared_point` supplied to `brm_nlme_model`. Only the shared entries of that
point are copied. The two forms cannot be combined.

Returns `(; stan, fixed, free, checked)`. `stan` is the full unconstrained
vector. `fixed` names and indexes the population, scalar, shared and covariance
coordinates; `free` names and indexes standardized subject coordinates.
Both sets include their values and partition the full vector. `checked`
is BRM's physical RK/Stan coordinate comparison. The function also inverts
the constructed point and checks the supplied theta, sigma, omega, eta and
shared values.
No caller input is mutated.
"""
function brm_nlme_joint_start(map::BRMNLMEJointMap; theta, sigma, omega, eta,
        subjects, shared_point=nothing)
    t, view = map.transport, map.view
    θ = Vector{Float64}(theta)
    σ = Vector{Float64}(sigma)
    ragged = _brm_nlme_ragged(view)
    Ω = ragged ? [Matrix{Float64}(block) for block in omega] : Matrix{Float64}(omega)
    H = ragged ? [Vector{Float64}(block) for block in eta] : Matrix{Float64}(eta)
    p = findall(==(:population), view.role)
    s = findall(==(:scalar), view.role)
    shared = findall(==(:shared_latent), view.role)
    estimated = sort!(vcat(p, shared))
    fitted_shared = !isempty(shared) && length(θ) == length(estimated)
    length(θ) in (length(p), length(estimated)) || throw(DimensionMismatch(
        "brm_nlme_joint_start: theta has $(length(θ)) entries, expected " *
        "$(length(p)) with shared_point or $(length(estimated)) with estimated shared coordinates"))
    fitted_shared && shared_point !== nothing && _brm_nlme_error(
        "brm_nlme_joint_start: estimated shared coordinates in theta and " *
        "shared_point cannot both supply the same values")
    length(σ) == length(s) || throw(DimensionMismatch(
        "brm_nlme_joint_start: sigma has $(length(σ)) entries, expected $(length(s))"))
    nη, nsubjects = length(view.block_margins), length(view.levels)
    order = _brm_nlme_joint_subject_order(view, subjects)
    if ragged
        length(Ω) == length(view.family_sizes) &&
            all(size(Ω[f]) == (K, K) for (f, K) in enumerate(view.family_sizes)) ||
            throw(DimensionMismatch("brm_nlme_joint_start: omega must have one square matrix per family"))
        length(H) == nsubjects &&
            all(length(H[order[i]]) == length(view.subject_coordinates[i]) for i in 1:nsubjects) ||
            throw(DimensionMismatch("brm_nlme_joint_start: eta lengths do not match subject layouts"))
    else
        size(Ω) == (nη, nη) || throw(DimensionMismatch(
            "brm_nlme_joint_start: omega has size $(size(Ω)), expected ($nη, $nη)"))
        size(H) == (nη, nsubjects) || throw(DimensionMismatch(
            "brm_nlme_joint_start: eta has size $(size(H)), expected ($nη, $nsubjects)"))
    end
    finite_omega = ragged ? all(all(isfinite, block) for block in Ω) : all(isfinite, Ω)
    finite_eta = ragged ? all(all(isfinite, block) for block in H) : all(isfinite, H)
    all(isfinite, θ) && all(isfinite, σ) && finite_omega && finite_eta ||
        _brm_nlme_error("brm_nlme_joint_start: all estimate coordinates must be finite")
    (ragged ? all(issymmetric, Ω) : issymmetric(Ω)) || _brm_nlme_error(
        "brm_nlme_joint_start: omega must be symmetric")
    u = zeros(Float64, length(view.coordinates))
    if !isempty(shared) && !fitted_shared
        shared_point === nothing && _brm_nlme_error(
            "brm_nlme_joint_start: $(length(shared)) shared latent coordinate(s) " *
            "need `shared_point`, a full packed unconstrained point from this RK model")
        length(shared_point) == length(u) || throw(DimensionMismatch(
            "brm_nlme_joint_start: shared_point has length $(length(shared_point)), " *
            "expected $(length(u))"))
        u[shared] .= shared_point[shared]
        all(isfinite, u[shared]) || _brm_nlme_error(
            "brm_nlme_joint_start: shared_point contains a nonfinite shared coordinate")
    end
    u[fitted_shared ? estimated : p] = θ
    u[s] = σ
    # The compiled model supplies the inverse transform for its correlation
    # factor. Start from its valid unit point, then replace only the constrained
    # covariance carriers and invert the whole physical parameter vector.
    covariance = NamedTuple[]
    used = falses(nη)
    for block in map.blocks
        (; family, indices) = block
        used[indices] .= true
        if !ragged
            other = setdiff(1:nη, indices)
            all(iszero, Ω[indices, other]) || _brm_nlme_error(
                "brm_nlme_joint_start: omega couples independent NLME blocks")
        end
        localΩ = ragged ? Ω[family] : Matrix(Ω[indices, indices])
        factor = cholesky(Symmetric(localΩ); check=false)
        issuccess(factor) || _brm_nlme_error(
            "brm_nlme_joint_start: an omega block is not positive definite")
        A = Matrix(factor.L)
        scales = sqrt.(diag(localΩ))
        Lcorr = Diagonal(1 ./ scales) * A
        for (i, j) in enumerate(order)
            if ragged
                for range in _brm_nlme_family_instances(view, i, family)
                    u[view.subject_coordinates[i][range]] = A \ H[j][range]
                end
            else
                u[view.subject_coordinates[i][indices]] = A \ H[indices, j]
            end
        end
        push!(covariance, (; block, scales, Lcorr))
    end
    all(used) || _brm_nlme_error(
        "brm_nlme_joint_start: an NLME subject margin has no covariance block")
    stan0 = brm_rk_point_to_stan(t, u)
    constrained = BridgeStan.param_constrain(map.stan_model, stan0)
    names = String.(BridgeStan.param_names(map.stan_model))
    pos = Dict(name => i for (i, name) in enumerate(names))
    length(pos) == length(names) || _brm_nlme_error(
        "brm_nlme_joint_start: Stan constrained parameter names are not unique")
    function put!(name, value)
        i = get(pos, name, nothing)
        i === nothing && _brm_nlme_error(
            "brm_nlme_joint_start: Stan constrained coordinate `$name` is absent")
        constrained[i] = value
    end
    for (; block, scales, Lcorr) in covariance
        for (pair, k) in zip(block.scales, block.scale_margins)
            pair.relation in (:identity, :exp) || _brm_nlme_error(
                "brm_nlme_joint_start: unsupported scale relation $(pair.relation)")
            put!(pair.stan_value, pair.relation === :exp ? log(scales[k]) : scales[k])
        end
        isnothing(block.factor) && continue
        for i in axes(Lcorr, 1), j in axes(Lcorr, 2)
            put!(_brm_stan_factor_name(block.factor, i, j), Lcorr[i, j])
        end
    end
    stan = BridgeStan.param_unconstrain(map.stan_model, constrained)
    # A standardized completion's Stan entries were mapped from the unit
    # covariance carriers; with the covariance written, map its draws again,
    # since its location or scale may read the covariance.
    if !isempty(t.completions)
        written = brm_stan_point_to_rk(t, stan)
        for block in t.completions
            written[block.rk_positions] = u[block.rk_positions]
        end
        stan = brm_rk_point_to_stan(t, written)
    end
    roundtrip = brm_nlme_joint_values(map, stan)
    same_omega = ragged ? all(isapprox(roundtrip.omega[f], Ω[f]; atol=1e-9, rtol=1e-9)
        for f in eachindex(Ω)) : isapprox(roundtrip.omega, Ω; atol=1e-9, rtol=1e-9)
    same_eta = ragged ? all(isapprox(roundtrip.eta[i], H[order[i]];
        atol=1e-9, rtol=1e-9) for i in 1:nsubjects) :
        isapprox(roundtrip.eta, H[:, order]; atol=1e-9, rtol=1e-9)
    isapprox(roundtrip.theta, u[p]; atol=1e-9, rtol=1e-9) &&
        isapprox(roundtrip.sigma, σ; atol=1e-9, rtol=1e-9) &&
        same_omega && same_eta &&
        isapprox(roundtrip.shared.values, u[shared]; atol=1e-9, rtol=1e-9) ||
        _brm_nlme_error("brm_nlme_joint_start: NLME-to-Stan round trip disagrees")
    checked = brm_check_coordinate_transport(t, map.rk, map.stan_model,
        brm_stan_point_to_rk(t, stan))
    fixed_indices = Int[]
    free_indices = Int[]
    for (j, k) in enumerate(t.permutation)
        if view.role[k] === :subject_effect
            push!(free_indices, j)
        else
            push!(fixed_indices, j)
        end
    end
    coords(indices) = (; indices, names=t.stan_names[indices], values=stan[indices])
    (; stan, fixed=coords(fixed_indices), free=coords(free_indices), checked)
end
