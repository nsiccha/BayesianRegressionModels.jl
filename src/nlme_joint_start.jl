# Semantic NLME estimates -> a complete unconstrained Stan point for the same BRMI.
# Keep the NLME partition and the RK/SB pairing as the two sources of truth.

"""
    BRMNLMEJointMap
    brm_nlme_joint_map(rk::RKBRMI, sb::SBBRMI; path, subject_group=nothing,
                       nested_groups=NamedTuple(), shared_groups=(), unit_partition=:subjects, kwargs...)

Prepare a bridge from natural subject effects and an NLME covariance to the
complete unconstrained coordinates of a compiled BridgeStan model. BRM
compiles `sb` itself at `path`, so the returned `stan_problem` is the exact
target whose coordinates are converted. Pass that problem to the sampler.
Both backends must lower the same BRMI instance. The NLME view must cover every RK coordinate,
and the semantic RK/Stan transport must pair every coordinate on both sides.
Models with several groupings require the same explicit subject ownership
arguments (`subject_group`, `nested_groups`, `shared_groups`) as
`brm_nlme_view`.
Shared latent variables may arrive in the fitted population vector or in an
explicit full packed `shared_point` from the RK model. Non-centered completions
read as unit draws (`RKBRMI(brmi; completions = :noncentered)`) are covered:
the transport moves their draws to the entries Stan samples. Student-t mixing
weights, centered Stan random effects, and
other incomplete pairings are refused rather than silently initialized.
"""
struct BRMNLMEJointMap{R<:RKBRMI,S<:SBBRMI,P,M}
    rk::R
    sb::S
    stan_problem::P
    stan_model::M
    view::BRMNLMEView
    transport::BRMCoordinateTransport
    blocks::Vector{NamedTuple}
end


# One entry per covariance family, in the view's family order: its coordinate
# record, its stratum (`nothing` outside a stratified block), its fixed
# covariance (`nothing` when estimated) and its margins' positions in
# `view.block_margins`.
function _brm_nlme_families(rk::RKBRMI, view::BRMNLMEView)
    families = map(enumerate(view.families)) do (family, f)
        indices = findall(m -> isequal(m.block, f.block), view.block_margins)
        f.fixed === nothing || return (; family, record=f.record, stratum=f.stratum,
            fixed=f.fixed, indices)
        length(indices) == length(f.record.margins) &&
            [(view.block_margins[i].predictor, view.block_margins[i].coefficient)
                for i in indices] == collect(f.record.margins) || _brm_nlme_error(
            "NLME covariance: random-effect block $(f.block) does not match the " *
            "NLME margin order")
        (; family, record=f.record, stratum=f.stratum, fixed=nothing, indices)
    end
    length(families) == length(unique(m.block for m in view.block_margins)) ||
        _brm_nlme_error("NLME covariance: random-effect blocks are not unique")
    families
end

# A family can occur once or several times in a subject. These compact η
# positions follow RaggedNLMELayout.subject_families exactly.
function _brm_nlme_family_instances(view::BRMNLMEView, i, family)
    ranges = UnitRange{Int}[]
    offset = 1
    for f in view.subject_families[i]
        K = view.family_sizes[f]
        f == family && push!(ranges, offset:(offset + K - 1))
        offset += K
    end
    ranges
end

function _brm_nlme_joint_subject_order(view::BRMNLMEView, subjects)
    length(subjects) == length(view.levels) || throw(DimensionMismatch(
        "brm_nlme_joint_start: $(length(subjects)) subject labels for " *
        "$(length(view.levels)) model levels"))
    order = Int[]
    for level in view.levels
        matches = findall(s -> isequal(s, level), subjects)
        length(matches) == 1 || _brm_nlme_error(
            "brm_nlme_joint_start: model level $(repr(level)) occurs " *
            "$(length(matches)) times in the supplied subject labels")
        push!(order, only(matches))
    end
    order
end

function _brm_nlme_joint_scale(values, record, K, stratum=nothing)
    scales = if isnothing(record.scales)
        value = _brm_rk_declaration_value(values, record.scale)
        _brm_nlme_stratum_scales(value, stratum)
    else
        known = get(record, :known_scales, nothing)
        [isnothing(name) ? known[k] :
            _brm_nlme_stratum_entry(_brm_rk_declaration_value(values, name), stratum)
            for (k, name) in enumerate(record.scales)]
    end
    length(scales) == K || _brm_nlme_error(
        "NLME covariance: random-effect scale of `$(record.group)` has " *
        "$(length(scales)) values for $K margins")
    all(x -> x isa Real && isfinite(x) && x > 0, scales) || _brm_nlme_error(
        "NLME covariance: a random-effect scale of `$(record.group)` is not " *
        "finite and positive")
    Float64.(scales)
end

# A block's scale vector, or one stratum's row of a stratified block's
# `levels(by) × K` scale matrix; a per-margin scale is a number, or one entry
# per stratum, and a correlation factor one `K × K` slice of the
# `K × K × levels(by)` array.
_brm_nlme_stratum_scales(value::Number, ::Nothing) = [value]
_brm_nlme_stratum_scales(value::AbstractVector, ::Nothing) = collect(value)
_brm_nlme_stratum_scales(value::AbstractMatrix, stratum::Int) = collect(value[stratum, :])
_brm_nlme_stratum_entry(value, ::Nothing) = value
_brm_nlme_stratum_entry(value::AbstractVector, stratum::Int) = value[stratum]
_brm_nlme_stratum_entry(value::AbstractArray{<:Any,3}, stratum::Int) = value[:, :, stratum]

# `diag(scale) L` of a block at the constrained values, its known scales and
# correlation included (a known margin's scale is its number; a known
# correlation's factor the Cholesky factor of the matrix).
function _brm_nlme_natural_factor(values, record, K, stratum)
    scale = _brm_nlme_joint_scale(values, record, K, stratum)
    Diagonal(scale) * _brm_rk_correlation_factor(values, record, K, stratum)
end

function _brm_rk_correlation_factor(values, record, K, stratum)
    known_cor = get(record, :known_cor, nothing)
    L = !isnothing(record.L) ? Matrix{Float64}(_brm_nlme_stratum_entry(
            _brm_rk_declaration_value(values, record.L), stratum)) :
        !isnothing(known_cor) ? Matrix{Float64}(cholesky(Symmetric(known_cor)).L) :
        Matrix{Float64}(I, K, K)
    size(L) == (K, K) || _brm_nlme_error(
        "NLME covariance: correlation factor of `$(record.group)` has size " *
        "$(size(L)), expected ($K, $K)")
    L
end

# The factor taking a family's standardized draws to its η: `diag(scale) L`, where
# a known margin's η is its effect over its known SD, so its scale here is 1.
function _brm_nlme_eta_factor(values, record, K, stratum)
    A = _brm_nlme_natural_factor(values, record, K, stratum)
    known = get(record, :known_scales, nothing)
    known === nothing ? A : Diagonal([k === nothing ? 1.0 : inv(k) for k in known]) * A
end

# The covariance of every family and the subject effects at a full RK
# unconstrained point, on the estimators' scale: η = diag(scale) L z for each block
# instance (`_brm_nlme_eta_factor`), the natural effects at every sampled margin.
# `omega` is one matrix per family for a nested view and one block-diagonal
# matrix otherwise; `eta` follows the view's subject order and compact layout.
function _brm_nlme_natural(rk::RKBRMI, view::BRMNLMEView, families, u::AbstractVector)
    values = _rk_constrained_values(rk, u)
    nη = length(view.block_margins)
    ragged = _brm_nlme_ragged(view)
    omega = ragged ? [zeros(Float64, K, K) for K in view.family_sizes] :
        zeros(Float64, nη, nη)
    eta = ragged ? [zeros(Float64, length(c)) for c in view.subject_coordinates] :
        zeros(Float64, nη, length(view.levels))
    for (; family, record, stratum, fixed, indices) in families
        K = length(indices)
        A = fixed !== nothing ? Matrix{Float64}(cholesky(Symmetric(fixed)).L) :
            _brm_nlme_eta_factor(values, record, K, stratum)
        if ragged
            omega[family] = A * A'
        else
            omega[indices, indices] = A * A'
        end
        for i in eachindex(view.levels)
            if ragged
                for range in _brm_nlme_family_instances(view, i, family)
                    eta[i][range] = A * u[view.subject_coordinates[i][range]]
                end
            else
                eta[indices, i] = A * u[view.subject_coordinates[i][indices]]
            end
        end
    end
    (; omega, eta)
end

"""
    brm_nlme_joint_values(map::BRMNLMEJointMap, stan_u)

Read a complete Stan unconstrained point back as
`(; theta, sigma, omega, eta, subjects, shared)`. `theta` contains ordinary
population coordinates; `shared` contains the names and unconstrained values
of shared latent coordinates in RK order, whether they were fitted or fixed.
`omega` is the covariance matrix
of natural effects (a known margin's η is its effect over its known SD); columns of
`eta` follow `subjects` in the NLME view's grouping-level order. The inverse uses
the validated semantic transport and the actual RK constrained scale/correlation
values.
"""
function brm_nlme_joint_values(map::BRMNLMEJointMap, stan_u::AbstractVector)
    t, view = map.transport, map.view
    length(stan_u) == length(t.stan_names) || throw(DimensionMismatch(
        "brm_nlme_joint_values: $(length(stan_u)) Stan coordinates for " *
        "$(length(t.stan_names)) compiled parameters"))
    all(isfinite, stan_u) || _brm_nlme_error(
        "brm_nlme_joint_values: Stan coordinates must be finite")
    u = brm_stan_point_to_rk(t, stan_u)
    (; omega, eta) = _brm_nlme_natural(map.rk, view, map.blocks, u)
    shared = findall(==(:shared_latent), view.role)
    (; theta=u[findall(==(:population), view.role)],
       sigma=u[findall(==(:scalar), view.role)], omega, eta,
       subjects=copy(view.levels),
       shared=(; names=view.coordinates[shared], values=u[shared]))
end
