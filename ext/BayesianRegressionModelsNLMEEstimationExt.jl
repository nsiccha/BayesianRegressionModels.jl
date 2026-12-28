module BayesianRegressionModelsNLMEEstimationExt

# The NLMEEstimation.jl model protocol for an RK-lowered BRM population model
# (`BRMNLMEModel`, from `brm_nlme_model`). The model declares
# `BatchedEvaluation`: the complete subject set uses one lockstep RK evaluation;
# subsets and explicit per-subject calls evaluate the selected unit partitions.
# Online SAEM keeps its existing population-gradient style selection. The
# retained draw mixture shares batched gradients across all subjects.
# Colored RK Hessian-vector products give all subjects' η Hessian
# blocks in one pass per η coordinate, so `empirical_bayes` uses `NewtonEBE`.
# Gaussian observations use one :observations query and colored forward
# pushforwards for all η Jacobians.

using BayesianRegressionModels
using ADTypes: AutoEnzyme
import DifferentiationInterface as DI
using LinearAlgebra
import Enzyme
import NLMEEstimation as NE
import ReactiveKernels: NumericalFailure, PartitionLocalityError
import ReactiveKernelsPPL as RKPPL
const BRM = BayesianRegressionModels

NE.nsubjects(m::BRM.BRMNLMEModel) = length(m.view.levels)

NE.nlme_layout(m::BRM.BRMNLMEModel) = BRM._brm_nlme_ragged(m.view) ?
    NE.RaggedNLMELayout(; ntheta=length(m.theta), nsigma=length(m.sigma),
        family_sizes=m.view.family_sizes, subject_families=m.view.subject_families) :
    NE.NLMELayout(; ntheta=length(m.theta), nsigma=length(m.sigma),
        eta_blocks=m.eta_blocks)

NE.evaluation_style(::BRM.BRMNLMEModel) = NE.BatchedEvaluation()

# A point where a numerical method cannot evaluate the model, such as an ODE
# solve that exceeds its step limit (`ReactiveKernels.NumericalFailure`), lies
# outside the model's support on RKBRMI: compiled Stan rejects it with a
# `domain_error`, and RKBRMI's sampler density is -Inf there
# (test/rk_ode_solve_failure.jl). NLMEEstimation takes that signal from a model
# as a `DomainError`: an estimator rejects such a trial point like one with a
# non-finite density, and at the point a search starts from it stays an error.
# Every other exception propagates unchanged.
function _in_support(evaluate)
    try
        return evaluate()
    catch err
        err isa NumericalFailure || rethrow()
        throw(DomainError(err, "BRMNLMEModel: this point lies outside the model's " *
            "support: " * sprint(showerror, err)))
    end
end

# Families whose covariance the model fixes (a non-centered completion's unit
# variance) or whose margins' SDs it holds (a block with known scales under a
# sampled correlation); NLMEEstimation estimates the rest.
function NE.fixed_omega(m::BRM.BRMNLMEModel)
    pairs = Pair{Int,NE.FixedOmega}[]
    for (f, family) in enumerate(m.view.families)
        if family.fixed !== nothing
            push!(pairs, f => NE.FixedOmega(family.fixed))
        else
            held = BRM._brm_nlme_held_sd(family.record)
            held === nothing || push!(pairs, f => NE.FixedOmega(; sd=held))
        end
    end
    isempty(pairs) ? nothing : pairs
end
# Preserve SAEM's population-gradient selection. Partitions remove repeated
# cell calls, but a full population pass still shares work: on 80 subjects ×
# 8 flat PK rows, the partition loop takes 0.365 ms versus 0.083 ms batched.
# This trait is separate from conditional subset routing below.
NE.saem_population_gradient_style(m::BRM.BRMNLMEModel) =
    m.cell_gradient === nothing || any(m.cell_query) do cell
        cell.elementwise && any(p -> length(p) > 1, cell.positions)
    end ? NE.BatchedEvaluation() : NE.PerSubjectEvaluation()
NE.saem_population_gradient_style(m::BRM.BRMNLMEModel, ::Val{:online}) =
    NE.saem_population_gradient_style(m)
NE.saem_population_gradient_style(::BRM.BRMNLMEModel, ::Val{:mixture}) =
    NE.BatchedEvaluation()
NE.provides_eta_hessian(::BRM.BRMNLMEModel) = true

# A nested model with subject cells declares each subject's η Hessian pattern
# (`BRM._brm_nlme_eta_sparsity`, built on first request), so NLMEEstimation
# computes sparse η Hessians from batched η gradients instead of asking for
# dense blocks; other models declare none.
function NE.eta_hessian_sparsity(m::BRM.BRMNLMEModel, i::Integer)
    patterns = BRM._brm_nlme_eta_sparsity(m)
    patterns === nothing ? nothing : patterns[i]
end
# Other numerical derivatives still use Enzyme. The RK pointwise query mixes
# active and constant overlay reads.
NE.ad_backend(::BRM.BRMNLMEModel) =
    AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))
BRM._brm_nlme_forward_backend(ad_backend::AutoEnzyme) =
    AutoEnzyme(; mode=BRM._brm_enzyme_mode(Enzyme.Forward, ad_backend))

# An NLME covariance block is packed as the log diagonal and raw lower
# triangle of its Cholesky factor C. BRM instead samples marginal scales τ and
# an LKJ correlation Cholesky factor R, with C = diag(τ) R. These helpers move
# the *authored* RK prior to NLME's ω measure; the standardized subject draws
# are omitted because NLMEEstimation supplies their Gaussian prior itself.
function _prior_entry(layout, position)
    only(e for e in layout.entries if e.offset <= position < e.offset + e.size)
end

function _scale_jacobian_derivative(entry, u)
    transform = entry.transform
    transform === :identity && return 0.0
    transform in (:exp, :floored, :upper) && return 1.0
    transform in (:interval, :logistic) && return 1 - 2 / (1 + exp(-u))
    BRM._brm_nlme_error("population prior: unsupported random-effect scale " *
        "transform `$transform` for `$(entry.name)`")
end

function _prior_omega_map(m::BRM.BRMNLMEModel, θ, σ, ω)
    length(θ) == length(m.theta) || throw(DimensionMismatch(
        "θ has length $(length(θ)); expected $(length(m.theta))"))
    length(σ) == length(m.sigma) || throw(DimensionMismatch(
        "σ has length $(length(σ)); expected $(length(m.sigma))"))
    length(ω) == NE.nomega(NE.nlme_layout(m)) || throw(DimensionMismatch(
        "ω has length $(length(ω)); expected $(NE.nomega(NE.nlme_layout(m)))"))
    _prior_omega_map(m, _prior_structure(m), θ, σ, ω)
end

# Which packed coordinates hold each covariance block's scales and LKJ factor,
# their layout entries, and the subject draws. None of it depends on the point,
# so it is read once per model: reading the coordinate records and matching
# coordinate names costs more than the RK prior query itself. A failed read is
# not cached, so an unsupported model keeps refusing every prior evaluation.
function _prior_structure(m::BRM.BRMNLMEModel)
    cached = m.prior_structure[]
    cached === nothing || return cached
    m.prior_structure[] = _read_prior_structure(m)
end

function _read_prior_structure(m::BRM.BRMNLMEModel)
    layout = m.backend.model.layout
    # The view's covariance families, in NLMELayout order: one per block, or
    # one per stratum of a stratified block.
    # A fixed family (a completion's unit variance) has no BRM coordinates: its
    # ω entries hold the fixed values and carry no prior. A family that holds some
    # margins' SDs has no scale coordinate at those margins (`held[i]`).
    families = map(m.view.families) do family
        K = family.size
        fixed = family.fixed !== nothing
        declared = BRM._brm_nlme_held_sd(family.record)
        held = declared === nothing ? falses(K) : BitVector(!isnothing(s) for s in declared)
        fixed || length(family.scales) == K - count(held) &&
            length(family.factor) == K * (K - 1) ÷ 2 || BRM._brm_nlme_error(
            "population prior: scale or correlation coordinates do not match the random-effect block")
        (; K, fixed, held, partial=any(held), scale_positions=family.scales,
            factor_positions=family.factor)
    end
    omega_positions = reduce(vcat,
        (vcat(f.scale_positions, f.factor_positions) for f in families); init=Int[])
    length(omega_positions) == NE.nomega(NE.nlme_layout(m)) -
            sum(f -> f.fixed ? f.K * (f.K + 1) ÷ 2 : count(f.held), families; init=0) ||
        BRM._brm_nlme_error("population prior: BRM covariance coordinates do not match NLME ω")
    families = map(families) do family
        scale_entries = map(family.scale_positions) do position
            entry = _prior_entry(layout, position)
            entry.transform in (:exp, :floored, :upper, :interval, :logistic) ||
                BRM._brm_nlme_error("population prior: unsupported scale transform " *
                    "`$(entry.transform)` for `$(entry.name)`")
            entry.sampling === nothing || BRM._brm_nlme_error(
                "population prior: external random-effect scale transforms are not covered")
            entry.lo isa Real && entry.hi isa Real || BRM._brm_nlme_error(
                "population prior: random-effect scale bounds must be fixed")
            entry
        end
        # One stratum's factor of a stratified block is one level of RK's
        # `:lkj_stack` (its P coordinates contiguous, each level under the
        # single-factor LKJ transform), so it maps as an `:lkj` factor does.
        for position in family.factor_positions
            entry = _prior_entry(layout, position)
            (entry.kind === :cholesky_corr && entry.transform === :lkj ||
             entry.kind === :array && entry.transform === :lkj_stack) ||
                BRM._brm_nlme_error("population prior: expected an LKJ correlation factor")
        end
        (; family..., scale_entries)
    end
    # BRM's standardized z prior is one N(0,1) per subject and margin at z=0.
    # NLMEEstimation owns the η prior, so the prior removes that constant term.
    z_constant = -sum(length, m.view.subject_coordinates) * log(2π) / 2
    (; families, omega_positions,
        subject_effects=findall(==(:subject_effect), m.view.role), z_constant)
end

function _prior_omega_map(m::BRM.BRMNLMEModel, structure, θ, σ, ω)
    chol = NE.omega_cholesky(NE.nlme_layout(m), ω)
    C = BRM._brm_nlme_ragged(m.view) ? chol : Matrix(chol)
    J = zeros(Float64, length(structure.omega_positions), length(ω))
    omega_positions = structure.omega_positions
    omega_logjac_gradient = Float64[]
    log_omega_jacobian = 0.0
    log_coordinate_jacobian = 0.0
    log_omega_jacobian_gradient = zeros(Float64, length(ω))
    saturated = false
    # Keep the supplied unconstrained point exactly. Only BRM's scale and
    # correlation coordinates are written, from C below; the subject draws sit
    # at z = 0.
    mapped = copy(m.unit)
    mapped[m.theta] = θ
    mapped[m.sigma] = σ
    mapped[structure.subject_effects] .= 0.0
    # Build the small covariance-coordinate Jacobian in the same block order
    # as NLMELayout. Row i has i raw Cholesky entries, its last stored as log.
    margin_start = 1
    omega_start = 1
    urow = 1
    for (family, (; K, fixed, held, partial, scale_positions, factor_positions, scale_entries)) in
            enumerate(structure.families)
        if fixed
            margin_start += K
            omega_start += K * (K + 1) ÷ 2
            continue
        end
        block = BRM._brm_nlme_ragged(m.view) ? C[family] :
            C[margin_start:(margin_start + K - 1), margin_start:(margin_start + K - 1)]
        τ = [norm(view(block, i, 1:i)) for i in 1:K]
        local_omega = [omega_start + i * (i - 1) ÷ 2 + j - 1 for i in 1:K, j in 1:K]
        nscales = length(scale_positions)
        scale_row = 0
        for i in 1:K
            # The density's measure, row by row, as a log ω_ii and log τ_i. An
            # unconstrained family is estimated in ω: |d(τ_i, L_i)/dω_i| =
            # C_ii² / τ_i^i. A family that holds some margins' SDs is estimated in
            # NLMEEstimation's (log sd, m), with m_ij = L_ij / L_ii: |dL_i/dm_i| =
            # L_ii^(i+1) for a held row and τ_i L_ii^(i+1) for a free one, so its
            # density is one over the free coordinates the search moves.
            diagonal = local_omega[i, i]
            ω_power = partial ? i + 1 : 2
            τ_power = partial && held[i] ? i + 1 : i
            log_omega_jacobian += ω_power * ω[diagonal] - τ_power * log(τ[i])
            for j in 1:i
                col = local_omega[i, j]
                dC = j == i ? block[i, i] : 1.0
                log_omega_jacobian_gradient[col] +=
                    (j == i ? ω_power : 0.0) - τ_power * block[i, j] * dC / τ[i]^2
            end
            held[i] && continue
            scale_row += 1
            scale_position = scale_positions[scale_row]
            entry = scale_entries[scale_row]
            mapped[scale_position] = RKPPL._unconstrain_elt(entry, τ[i])
            scale_logjac = RKPPL._logjac_elt(entry, mapped[scale_position])
            log_coordinate_jacobian += scale_logjac
            push!(omega_logjac_gradient,
                _scale_jacobian_derivative(entry, mapped[scale_position]))
            inverse_derivative = (entry.transform === :upper ? -1.0 : 1.0) *
                exp(-scale_logjac)
            for j in 1:i
                col = local_omega[i, j]
                dC = j == i ? block[i, i] : 1.0
                J[urow + scale_row - 1, col] = inverse_derivative * block[i, j] * dC / τ[i]
            end
        end
        factor_index = 1
        for i in 2:K, j in 1:(i - 1)
            position = factor_positions[factor_index]
            # The LKJ coordinate is atanh of the partial correlation
            # C[i,j] / ‖C[i,j:i]‖, i.e. asinh(C[i,j] / ‖C[i,j+1:i]‖). That form
            # is finite for every finite ω, while the partial correlation
            # itself rounds to ±1 once ‖C[i,j+1:i]‖ ≪ |C[i,j]|.
            mapped[position] = asinh(block[i, j] / norm(view(block, i, (j + 1):i)))
            z = tanh(mapped[position])
            # Past |u| ≈ 19, tanh(u) rounds to ±1: RK's LKJ log-Jacobian
            # log(1 - tanh(u)²) is then -Inf and the ω density underflows.
            abs(z) < 1 || (saturated = true)
            push!(omega_logjac_gradient, -(i - j + 1) * z)
            S = sum(abs2, view(block, i, j:i))
            T = sum(abs2, view(block, i, (j + 1):i))
            for k in j:i
                col = local_omega[i, k]
                du_dC = k == j ? inv(sqrt(S)) :
                    -block[i, j] * block[i, k] / (sqrt(S) * T)
                J[urow + nscales + factor_index - 1, col] =
                    du_dC * (k == i ? block[i, i] : 1.0)
            end
            factor_index += 1
        end
        if K > 1
            log_coordinate_jacobian += RKPPL.lkj_chol_logjac(mapped[factor_positions], K)
        end
        margin_start += K
        omega_start += K * (K + 1) ÷ 2
        urow += nscales + K * (K - 1) ÷ 2
    end
    correction = log_omega_jacobian - log_coordinate_jacobian
    (; mapped, omega_positions, J, omega_logjac_gradient,
        log_omega_jacobian_gradient, correction, saturated,
        structure.z_constant)
end

# A finite ω whose correlation coordinate saturates has an underflowed prior
# density in BRM's coordinates: its log is -Inf, and its gradient is undefined.
# NLMEEstimation's M-step line search and FOCE(I) objective reject such a trial.
function NE.population_logprior(m::BRM.BRMNLMEModel, θ, σ, ω)
    mapping = _prior_omega_map(m, θ, σ, ω)
    mapping.saturated && return -Inf
    BRM._rk_nlme_population_prior_value(m.population_prior, mapping.mapped) +
        mapping.correction - mapping.z_constant
end

function NE.population_logprior_and_gradient(m::BRM.BRMNLMEModel, θ, σ, ω)
    mapping = _prior_omega_map(m, θ, σ, ω)
    mapping.saturated && return -Inf, fill(NaN, length(θ)), fill(NaN, length(σ)),
        fill(NaN, length(ω))
    value, gradient = BRM._rk_nlme_population_prior_value_gradient(
        m.population_prior, mapping.mapped)
    gω = mapping.J' *
        (gradient[mapping.omega_positions] - mapping.omega_logjac_gradient) +
        mapping.log_omega_jacobian_gradient
    value + mapping.correction - mapping.z_constant,
        gradient[m.theta], gradient[m.sigma], gω
end

# brm_nlme_start: pack the natural covariance as ω, then map ω back onto BRM's
# authored scale and correlation coordinates. Both must reproduce the point.
function BRM._brm_nlme_start_coordinates(m::BRM.BRMNLMEModel, θ, σ, Ω, u)
    layout = NE.nlme_layout(m)
    ω = NE.omega_parameters(layout, Ω)
    unpacked = NE.omega_matrix(layout, ω)
    same = BRM._brm_nlme_ragged(m.view) ?
        all(isapprox(a, b; rtol=1e-10, atol=1e-12) for (a, b) in zip(unpacked, Ω)) :
        isapprox(unpacked, Ω; rtol=1e-10, atol=1e-12)
    same || BRM._brm_nlme_error(
        "brm_nlme_start: NLMEEstimation's ω does not reproduce the covariance")
    mapping = _prior_omega_map(m, θ, σ, ω)
    positions = mapping.omega_positions
    max_error = maximum(abs.(mapping.mapped[positions] .- u[positions]); init=0.0)
    max_error <= 1e-8 * (1 + maximum(abs, u[positions]; init=0.0)) ||
        BRM._brm_nlme_error("brm_nlme_start: ω maps back to BRM covariance " *
            "coordinates $max_error away from the point")
    population_logprior = NE.population_logprior(m, θ, σ, ω)
    isfinite(population_logprior) || BRM._brm_nlme_error(
        "brm_nlme_start: the population log prior is $population_logprior at the point")
    (; omega=ω, population_logprior, max_error)
end

NE.population_prior_provenance(m::BRM.BRMNLMEModel) = (
    source=:BRM_RK_authored_priors,
    theta=copy(m.view.coordinates[m.theta]),
    sigma=copy(m.view.coordinates[m.sigma]),
    omega=:NLME_log_Cholesky,
    subject_prior=:NLMEEstimation,
)

function _check_subjects(m::BRM.BRMNLMEModel, subjects)
    n = length(m.view.levels)
    all(i -> 1 <= i <= n, subjects) || throw(ArgumentError(
        "subjects $subjects are outside 1:$n"))
    allunique(subjects) || throw(ArgumentError(
        "subjects $subjects are not unique; one lockstep evaluation holds one η per subject"))
    nothing
end

# All subjects' random effects with column `k` of `H` placed at subject
# `subjects[k]` and the other subjects at zero; by conditional independence the
# other subjects' values do not affect the batch's.
function _batch_eta(m::BRM.BRMNLMEModel, subjects, H::AbstractMatrix)
    BRM._brm_nlme_ragged(m.view) && throw(DimensionMismatch(
        "ragged subjects need one compact η vector per subject, not a matrix"))
    size(H, 2) == length(subjects) || throw(DimensionMismatch(
        "η matrix has $(size(H, 2)) columns for $(length(subjects)) subjects"))
    _check_subjects(m, subjects)
    full = zeros(promote_type(Float64, eltype(H)), size(H, 1), length(m.view.levels))
    full[:, subjects] .= H
    full
end

function _batch_eta(m::BRM.BRMNLMEModel, subjects,
        H::AbstractVector{<:AbstractVector})
    length(H) == length(subjects) || throw(DimensionMismatch(
        "η has $(length(H)) subject vectors for $(length(subjects)) subjects"))
    _check_subjects(m, subjects)
    full = [zeros(Float64, length(block)) for block in m.view.subject_coordinates]
    for (k, i) in enumerate(subjects)
        length(H[k]) == length(full[i]) || throw(DimensionMismatch(
            "subject $i η has length $(length(H[k])), expected $(length(full[i]))"))
        full[i] = Vector{Float64}(H[k])
    end
    full
end

# NLMEEstimation's generic batched population derivative expands a selected
# η batch inside the differentiated function. That allocation has no θ/σ
# derivative, and for ragged subjects Enzyme cannot compile its nested-vector
# mutation. Expand the constant η batch first, then differentiate only the
# population coordinates through the one lockstep RK likelihood query.
#
# Enzyme's argument lowering asserts on a large BRMNLMEModel passed as a
# constant, even when the differentiated function only sums its active input.
# Keep the differentiated batch context to the conditional-likelihood inputs.
_population_context(m::BRM.BRMNLMEModel) =
    (; unit=m.unit, theta=m.theta, sigma=m.sigma,
       subject_coordinates=m.view.subject_coordinates,
       nsubjects=length(m.view.levels), pointwise=m.pointwise,
       attribution=m.attribution)

function _population_objective(x, context, subjects, full, ntheta)
    u = BRM._brm_nlme_pack_point(context.unit, context.theta, context.sigma,
        context.subject_coordinates, view(x, 1:ntheta),
        view(x, ntheta+1:length(x)), full)
    values = BRM._brm_nlme_sum_by_subject(context.attribution, context.nsubjects,
        BRM._rk_pointwise_values(context.pointwise, u))
    sum(values[subjects])
end

# Enzyme compiles every shadow accumulation of a reverse pass as an atomic
# update whenever the process has more than one default-pool thread, whether or
# not another thread can reach the shadow (reactivekernels-use §7an). An atomic
# update rounds the multiply and the add separately where a plain one may fuse
# them, so this serial gradient differed in its last bits between a one-thread
# and a four-thread process, which changed a seeded SAEM fit (snag
# event-kernel-pop-1ec6dab9), and every update paid a compare-and-swap. The
# derivative's shadows are its own: DifferentiationInterface allocates the
# gradient of the fresh `vcat(θ, σ)`, and every other argument is a `Constant`.
# So a mode that leaves the choice to Enzyme takes plain updates, as RK's
# prepared operators do. Enzyme still keeps atomic updates in code that starts
# or waits for a task, and a mode that chose either way is kept. Only an Enzyme
# with the switch (`set_atomic_add`, the dogfood line) defines the method.
_owned_shadow_backend(backend) = backend
@static if isdefined(Enzyme, :set_atomic_add)
    _owned_shadow_backend(backend::AutoEnzyme{<:Enzyme.ReverseMode,A}) where {A} =
        Enzyme.atomic_add(backend.mode) === nothing ?
            AutoEnzyme(; mode=Enzyme.set_atomic_add(backend.mode, false),
                function_annotation=A) : backend
end

function NE._saem_population_value_gradient(::NE.BatchedEvaluation,
        m::BRM.BRMNLMEModel, subjects, θ, σ, H)
    length(θ) == length(m.theta) || throw(DimensionMismatch(
        "θ has length $(length(θ)), expected $(length(m.theta))"))
    length(σ) == length(m.sigma) || throw(DimensionMismatch(
        "σ has length $(length(σ)), expected $(length(m.sigma))"))
    full = _batch_eta(m, subjects, H)
    _in_support() do
        DI.value_and_gradient(_population_objective,
            _owned_shadow_backend(NE.ad_backend(m)), vcat(θ, σ),
            DI.Constant(_population_context(m)), DI.Constant(subjects),
            DI.Constant(full), DI.Constant(length(θ)))
    end
end

# Gaussian moments and Jacobians still evaluate all requested subjects in one
# joint RK pass.
NE.observation_model(m::BRM.BRMNLMEModel) =
    m.observations_query === nothing || m.observations_pushforward === nothing ?
        nothing : NE.GaussianObservations()

function NE.observations(m::BRM.BRMNLMEModel, subjects::AbstractVector{<:Integer})
    NE.observation_model(m) isa NE.GaussianObservations || throw(ArgumentError(
        "BRMNLMEModel has no prepared Gaussian observation model"))
    _check_subjects(m, subjects)
    [copy(m.observed[i]) for i in subjects]
end

function NE.observation_moments(m::BRM.BRMNLMEModel,
        subjects::AbstractVector{<:Integer}, θ, σ, H)
    NE.observation_model(m) isa NE.GaussianObservations || throw(ArgumentError(
        "BRMNLMEModel has no prepared Gaussian observation model"))
    u = BRM._brm_nlme_point(m, θ, σ, _batch_eta(m, subjects, H))
    moments = _in_support() do
        BRM._brm_nlme_moments(m, BRM._rk_observation_values(m.observations_query, u))
    end
    moments[subjects]
end

function NE.observation_moments_and_jacobians(m::BRM.BRMNLMEModel,
        subjects::AbstractVector{<:Integer}, θ, σ, H)
    NE.observation_model(m) isa NE.GaussianObservations || throw(ArgumentError(
        "BRMNLMEModel has no prepared Gaussian observation model"))
    u = BRM._brm_nlme_point(m, θ, σ, _batch_eta(m, subjects, H))
    values, tangents = _in_support() do
        BRM._rk_observation_value_and_pushforward(m.observations_pushforward, u)
    end
    moments = BRM._brm_nlme_moments(m, values, tangents)
    moments[subjects]
end

# A proper subset evaluates only its units. The complete subject set retains
# the whole-model sweep, which shares work across every unit. This replaces
# the old fixed rule that any batch of two or more swept the whole model.
function _partition_batch(m::BRM.BRMNLMEModel, subjects, H::AbstractMatrix)
    (m.cell_gradient === nothing || length(subjects) == length(m.view.levels)) &&
        return nothing
    BRM._brm_nlme_ragged(m.view) && throw(DimensionMismatch(
        "ragged subjects need one compact η vector per subject, not a matrix"))
    size(H, 2) == length(subjects) || throw(DimensionMismatch(
        "η matrix has $(size(H, 2)) columns for $(length(subjects)) subjects"))
    size(H, 1) == length(m.view.block_margins) || throw(DimensionMismatch(
        "η matrix has $(size(H, 1)) rows, expected $(length(m.view.block_margins))"))
    _check_subjects(m, subjects)
    [(i, view(H, :, k)) for (k, i) in enumerate(subjects)]
end

function _partition_batch(m::BRM.BRMNLMEModel, subjects,
        H::AbstractVector{<:AbstractVector})
    (m.cell_gradient === nothing || length(subjects) == length(m.view.levels)) &&
        return nothing
    length(H) == length(subjects) || throw(DimensionMismatch(
        "η has $(length(H)) vectors for $(length(subjects)) subjects"))
    _check_subjects(m, subjects)
    [(i, H[k]) for (k, i) in enumerate(subjects)]
end

function _partition_batch(m, subjects, θ, σ, H)
    units = _partition_batch(m, subjects, H)
    units === nothing && return nothing
    length(θ) == length(m.theta) || throw(DimensionMismatch(
        "θ has length $(length(θ)), expected $(length(m.theta))"))
    length(σ) == length(m.sigma) || throw(DimensionMismatch(
        "σ has length $(length(σ)), expected $(length(m.sigma))"))
    units
end

function NE.conditional_loglikelihoods(m::BRM.BRMNLMEModel, subjects, θ, σ, H)
    units = _partition_batch(m, subjects, θ, σ, H)
    units === nothing || return _in_support() do
        Float64[BRM.brm_nlme_loglikelihood(m, i, θ, σ, η) for (i, η) in units]
    end
    full = _batch_eta(m, subjects, H)
    values = _in_support(() -> BRM.brm_nlme_loglikelihoods(m, θ, σ, full))
    values[subjects]
end

NE.conditional_loglikelihood(m::BRM.BRMNLMEModel, i::Integer, θ, σ, η) =
    _in_support(() -> BRM.brm_nlme_loglikelihood(m, i, θ, σ, η))

NE.conditional_loglikelihood_and_gradient(m::BRM.BRMNLMEModel,
        i::Integer, θ, σ, η) =
    _in_support(() -> BRM.brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, η))

# The same prepared unit-partition sampler also differentiates the population
# coordinates. SAEM can use this protocol method without compiling a reverse
# derivative of the entire batched RK evaluation.
function NE.conditional_loglikelihood_and_population_gradient(m::BRM.BRMNLMEModel,
        i::Integer, θ, σ, η)
    value, indices, selected_gradient, _ = _in_support() do
        BRM._brm_nlme_cell_value_and_selected_gradient(m, i, θ, σ, η)
    end
    gθ = [selected_gradient[searchsortedfirst(indices, j)] for j in m.theta]
    gσ = [selected_gradient[searchsortedfirst(indices, j)] for j in m.sigma]
    value, gθ, gσ
end

function NE.conditional_loglikelihoods_and_gradients(m::BRM.BRMNLMEModel, subjects, θ, σ, H)
    units = _partition_batch(m, subjects, θ, σ, H)
    if units !== nothing
        result = _in_support() do
            [BRM.brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, η) for (i, η) in units]
        end
        values = Float64[first(r) for r in result]
        gradients = Vector{Float64}[last(r) for r in result]
        G = H isa AbstractMatrix ? (isempty(gradients) ? zeros(size(H, 1), 0) :
            hcat(gradients...)) : gradients
        return values, G
    end
    full = _batch_eta(m, subjects, H)
    values, G = _in_support(() -> BRM.brm_nlme_loglikelihoods_and_gradients(m, θ, σ, full))
    values[subjects], G isa AbstractMatrix ? G[:, subjects] : G[subjects]
end

function NE.conditional_loglikelihood_hessian_blocks(m::BRM.BRMNLMEModel, subjects, θ, σ, H)
    full = _batch_eta(m, subjects, H)
    blocks = _in_support(() -> BRM._brm_nlme_hessian_blocks(m, θ, σ, full))
    blocks[subjects]
end

# ── Integrated families: the sparse Laplace (src/nlme_laplace_sparse.jl) ─────
#
# The model's packed point holds every block at unit scales and an identity
# factor (`m.unit`), so its standardized draws are the natural η. For a set of
# integrated families, their blocks' scale and correlation coordinates come
# from ω instead (`_prior_omega_map`) and their draws are integrated by one
# sparse Laplace over the same RK program; the sampled families stay at the
# unit point, so their η enter as given. Each family's natural effects are
# u = C z, with C its Cholesky factor from ω, and a Laplace is invariant under
# that linear map: the sparse Laplace in z is the protocol's in u.

# Each entry of subject `i`'s η: its family and the packed coordinate it sits at.
function _eta_entries(m::BRM.BRMNLMEModel, i)
    families = reduce(vcat, (fill(f, m.view.family_sizes[f])
        for f in m.view.subject_families[i]); init=Int[])
    length(families) == length(m.view.subject_coordinates[i]) || BRM._brm_nlme_error(
        "integrated families: internal: subject $i has $(length(families)) η " *
        "entries by family and $(length(m.view.subject_coordinates[i])) coordinates")
    families, m.view.subject_coordinates[i]
end

# Each family's Cholesky factor at ω.
function _family_cholesky(m::BRM.BRMNLMEModel, ω)
    layout = NE.nlme_layout(m)
    BRM._brm_nlme_ragged(m.view) && return [Matrix(L) for L in NE.omega_cholesky(layout, ω)]
    L = Matrix(NE.omega_cholesky(layout, ω))
    starts = cumsum(vcat(1, m.view.family_sizes))
    [L[starts[f]:(starts[f + 1] - 1), starts[f]:(starts[f + 1] - 1)]
        for f in eachindex(m.view.family_sizes)]
end

# A problem holds its last search, CHOLMOD factor and AD workspaces as mutable
# state, so one call at a time may use it. Calls on several tasks
# (`WarmupHMCNUTS(threads = true)`) each take their own from the set's pool, at most
# one per Julia thread (`BRM._brm_nlme_with_pooled`). The state of a mode search
# refers to the problem's factor, which the next search overwrites: `f` holds the
# problem until it has read everything it needs. A search starts from the prior,
# so a call's result does not depend on which problem ran it.
function _with_laplace(f::F, m::BRM.BRMNLMEModel, integrated) where {F}
    pool = _laplace_pool(m, sort!(unique(collect(Int, integrated))))
    pool isa Exception && throw(pool)
    BRM._brm_nlme_with_pooled(f, () -> _copy_laplace_problem(pool), pool)
end

# The pool of a set of families, its first problem built on first use, or the
# refusal of a set the sparse Laplace does not take.
_laplace_pool(m::BRM.BRMNLMEModel, key) = lock(m.laplace_lock) do
    get!(m.laplace, key) do
        built = _build_laplace_problem(m, key)
        built isa Exception ? built : BRM._brm_nlme_pool(built)
    end
end

# A further problem, for a call that overlaps the others: a copy of one no call
# is using, since an evaluation writes its workspaces and prepares some on first
# use. The backend and its data are read-only, so the copies share them.
function _copy_laplace_problem(pool)
    BRM._brm_nlme_check_overlap()
    L = BRM._brm_nlme_take_idle!(pool)
    try
        shared = IdDict{Any,Any}(L.p.backend => L.p.backend)
        merge(L, (; p=Base.deepcopy_internal(L.p, shared)))
    finally
        BRM._brm_nlme_return!(pool, L)
    end
end

# A structural refusal is kept, so optional capability probes return false
# without rebuilding. Explicit integration rethrows the original diagnostic.
function _build_laplace_problem(m::BRM.BRMNLMEModel, key)
    try
        _new_laplace_problem(m, key)
    catch err
        err isa Union{BRM.BRMNLMEViewError,PartitionLocalityError} || rethrow()
        err
    end
end

# The sparse Laplace problem of a set of families: its blocks are exactly those
# families' blocks, and each of its terms belongs to the subject the model
# attributes its density to.
function _new_laplace_problem(m::BRM.BRMNLMEModel, key)
    nf = length(m.view.families)
    all(f -> 1 <= f <= nf, key) || throw(ArgumentError(
        "integrated families $key are outside 1:$nf"))
    isempty(key) && throw(ArgumentError("integrated families: the set is empty"))
    families = m.view.families[key]
    for (f, family) in zip(key, families)
        family.fixed === nothing || BRM._brm_nlme_error("integrated families: " *
            "family $f has a fixed covariance (a completion), which the sparse " *
            "Laplace does not integrate")
        family.stratum === nothing || BRM._brm_nlme_error("integrated families: " *
            "family $f is one stratum of a stratified block, which the sparse " *
            "Laplace does not integrate yet")
    end
    groups = unique(Symbol[BRM._brm_spl_record_group(f.record) for f in families])
    declarations = Set(BRM._brm_spl_record_declaration(f.record) for f in families)
    p = BRM._brm_sparse_laplace_problem(m.backend, groups;
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), tol=1e-24, maxiter=BRM._BRM_LAP_MAXITER,
        declarations)
    # its integrated draws are exactly the families' instances
    mine = Int[]
    for i in eachindex(m.view.levels)
        fam, pos = _eta_entries(m, i)
        append!(mine, pos[fam .∈ Ref(key)])
    end
    sort(mine) == sort(p.integrated) || BRM._brm_nlme_error("integrated families: " *
        "internal: the sparse Laplace integrates other draws than families $key own")
    attribution = Dict(m.attribution)
    owners = BRM._brm_spl_term_owners(p) do name, k
        haskey(attribution, name) || BRM._brm_nlme_error("integrated families: " *
            "observation `$name` belongs to no subject")
        attribution[name][k]
    end
    zof = zeros(Int, length(m.unit)); zof[p.integrated] .= eachindex(p.integrated)
    pof = zeros(Int, length(m.unit)); pof[p.population] .= eachindex(p.population)
    (; p, key, owners, zof, pof)
end

# brm_ladder_fit's rung 3 (src/laplace_ladder.jl): SAEM on the units from a
# packed point, integrating the families of the plan's admitted terms. Its
# estimate goes back to a packed point with each unit's draws standardized
# by its families' Cholesky factors (`brm_nlme_draws` takes them so).
function BRM._brm_ladder_saem(backend::BRM.RKBRMI, u, admitted; ad_backend,
        subject_group, nested_groups, shared_groups, rng, options)
    m = BRM.brm_nlme_model(backend; ad_backend, subject_group, nested_groups,
        shared_groups)
    s = BRM.brm_nlme_start(m, u)
    integrated = [f for (f, family) in enumerate(m.view.families)
        if family.fixed === nothing && family.stratum === nothing &&
            BRM._brm_spl_record_declaration(family.record) in admitted]
    fit = options === nothing ?
        NE.saem(m, s.theta, s.sigma, s.omega; integrated, η0=s.eta, rng) :
        NE.saem(m, s.theta, s.sigma, s.omega; integrated, η0=s.eta, rng, options)
    chol = _family_cholesky(m, fit.omega)
    unit_draws = map(eachindex(m.view.levels)) do i
        η = BRM._brm_nlme_subject_eta(fit.eta, i)
        z = Vector{Float64}(undef, length(η))
        offset = 0
        for f in m.view.subject_families[i]
            r = (offset + 1):(offset + m.view.family_sizes[f])
            z[r] .= LowerTriangular(chol[f]) \ Vector{Float64}(η[r])
            offset += length(r)
        end
        reshape(z, :, 1)
    end
    point = vec(BRM.brm_nlme_draws(m, fit.theta, fit.sigma, fit.omega, unit_draws))
    (; point, fit, integrated)
end

# NLMEEstimation 0.2.3's Laplace-gradient hook (`laplace_marginals_and_gradient`
# is `laplace_conditionals_and_population_gradient` with every family
# integrated), where the sparse Laplace integrates every family: none is a
# fixed completion family or a stratum, and the model's shape is one it takes.
function NE.provides_laplace_gradient(m::BRM.BRMNLMEModel)
    all(f -> f.fixed === nothing && f.stratum === nothing, m.view.families) ||
        return false
    key = collect(eachindex(m.view.families))
    !(_laplace_pool(m, key) isa Exception)
end

# The packed point of (θ, σ, ω, H) for a set of families, and the problem's
# warm start from H's integrated entries (z = C⁻¹ u per instance). Subjects
# outside `subjects` keep their sampled η at zero and their previous modes.
function _laplace_point(m::BRM.BRMNLMEModel, L, subjects, θ, σ, ω, H)
    _check_subjects(m, subjects)
    mapping = _prior_omega_map(m, θ, σ, ω)
    mapping.saturated && return nothing, mapping
    u = copy(m.unit)
    u[m.theta] .= θ
    u[m.sigma] .= σ
    for f in L.key
        family = m.view.families[f]
        u[family.scales] .= mapping.mapped[family.scales]
        u[family.factor] .= mapping.mapped[family.factor]
    end
    chol = _family_cholesky(m, ω)
    full = _batch_eta(m, subjects, H)
    for i in subjects
        η = BRM._brm_nlme_subject_eta(full, i)
        _, pos = _eta_entries(m, i)
        offset = 0
        for f in m.view.subject_families[i]
            K = m.view.family_sizes[f]
            r = (offset + 1):(offset + K)
            if f in L.key
                L.p.u[pos[r]] .= LowerTriangular(chol[f]) \ Vector{Float64}(η[r])
            else
                u[pos[r]] .= η[r]
            end
            offset += K
        end
    end
    u, mapping
end

# Each pooled problem has a fixed family set. With all families integrated
# the population point is the same for every subject subset. Cache the
# completed paths there, then select the requested subjects on each call.
# Otherwise retry with failed subjects' sampled effects reset to zero.
function _laplace_state(m::BRM.BRMNLMEModel, L, subjects, θ, σ, ω, H)
    kept = trues(length(subjects))
    u, mapping = _laplace_point(m, L, subjects, θ, σ, ω, H)
    u === nothing && return nothing, mapping, kept
    integrated = length(L.key) == length(m.view.families)
    while true
        state = BRM._brm_spl_mode!(L.p, u[L.p.population]; owners=integrated ? L.owners : nothing)
        state.finite && return state, mapping, kept
        units = Set(L.owners[t] for t in findall(state.failed))
        failed = kept .& [i in units for i in subjects]
        if integrated
            kept[failed] .= false
            return any(kept) ? get(state, :partial, nothing) : nothing, mapping, kept
        end
        any(failed) && failed != kept || return nothing, mapping, kept
        for i in subjects[failed]
            pos = m.view.subject_coordinates[i]
            u[pos] .= view(m.unit, pos)
        end
        kept[failed] .= false
    end
end

# The subjects' values: -Inf for each one the state does not hold.
function _laplace_values(m, L, state, subjects, kept)
    ℓ = fill(-Inf, length(subjects))
    state === nothing || (ℓ[kept] .= BRM._brm_spl_unit_values(L.p, state, L.owners,
        length(m.view.levels))[subjects[kept]])
    ℓ
end

NE.laplace_conditionals_and_gradients(m::BRM.BRMNLMEModel, integrated, subjects,
        θ, σ, ω, H) = _with_laplace(m, integrated) do L
    _laplace_gradients(m, L, subjects, θ, σ, ω, H)
end
function _laplace_gradients(m, L, subjects, θ, σ, ω, H)
    state, _, kept = _in_support(() -> _laplace_state(m, L, subjects, θ, σ, ω, H))
    G = H isa AbstractMatrix ? zeros(Float64, size(H)) :
        [zeros(Float64, length(h)) for h in H]
    ℓ = _laplace_values(m, L, state, subjects, kept)
    # With no sampled effects every entry of G is zero by contract.
    (state === nothing || length(L.key) == length(m.view.families)) && return ℓ, G
    _, g = _in_support(() -> BRM._brm_spl_value_and_gradient(L.p, state; prior=false))
    for (k, i) in enumerate(subjects)
        kept[k] || continue
        fam, pos = _eta_entries(m, i)
        for (e, (f, q)) in enumerate(zip(fam, pos))
            f in L.key && continue
            gk = g[L.pof[q]]
            H isa AbstractMatrix ? (G[e, k] = gk) : (G[k][e] = gk)
        end
    end
    ℓ, G
end

NE.laplace_conditional_moments(m::BRM.BRMNLMEModel, integrated, subjects, θ, σ, ω, H) =
    _with_laplace(m, integrated) do L
        _laplace_moments(m, L, subjects, θ, σ, ω, H)
    end
function _laplace_moments(m, L, subjects, θ, σ, ω, H)
    state, _, kept = _in_support(() -> _laplace_state(m, L, subjects, θ, σ, ω, H))
    M = H isa AbstractMatrix ? Matrix{Float64}(H) : [Vector{Float64}(h) for h in H]
    ℓ = _laplace_values(m, L, state, subjects, kept)
    state === nothing && return ℓ, M, [Matrix{Float64}[] for _ in subjects]
    chol = _family_cholesky(m, ω)
    sets = Vector{Int}[]; owners = Tuple{Int,Int,UnitRange{Int}}[]
    for (k, i) in enumerate(subjects)
        kept[k] || continue
        _, pos = _eta_entries(m, i)
        offset = 0
        for f in m.view.subject_families[i]
            K = m.view.family_sizes[f]
            r = (offset + 1):(offset + K)
            if f in L.key
                push!(sets, L.zof[pos[r]])
                push!(owners, (k, f, r))
            end
            offset += K
        end
    end
    blocks = _in_support(() -> BRM._brm_spl_inverse_blocks(L.p, state, sets))
    C = [Matrix{Float64}[] for _ in subjects]
    for ((k, f, r), set, S) in zip(owners, sets, blocks)
        Lf = LowerTriangular(chol[f])
        û = Lf * state.z[set]
        H isa AbstractMatrix ? (M[r, k] .= û) : (M[k][r] .= û)
        push!(C[k], Matrix(Symmetric(Lf * S * Lf')))
    end
    ℓ, M, C
end

NE.laplace_conditionals_and_population_gradient(m::BRM.BRMNLMEModel, integrated,
        subjects, θ, σ, ω, H) = _with_laplace(m, integrated) do L
    _laplace_population_gradient(m, L, subjects, θ, σ, ω, H)
end
function _laplace_population_gradient(m, L, subjects, θ, σ, ω, H)
    state, mapping, kept = _in_support(() -> _laplace_state(m, L, subjects, θ, σ, ω, H))
    ℓ = _laplace_values(m, L, state, subjects, kept)
    # The gradient is of the sum over the batch, which one infeasible subject leaves
    # without a value.
    (state === nothing || !all(kept)) && return ℓ, fill(NaN, length(θ)),
        fill(NaN, length(σ)), fill(NaN, length(ω))
    chosen = falses(length(m.view.levels)); chosen[subjects] .= true
    _, g = _in_support() do
        BRM._brm_spl_value_and_gradient(L.p, state; prior=false, active=chosen[L.owners])
    end
    packed = zeros(length(m.unit))
    packed[L.p.population] .= g
    # ω moves only the integrated families' scale and correlation coordinates
    integrated_positions = Set(q for f in L.key
        for q in vcat(m.view.families[f].scales, m.view.families[f].factor))
    gcoords = [q in integrated_positions ? packed[q] : 0.0 for q in mapping.omega_positions]
    ℓ, packed[m.theta], packed[m.sigma], mapping.J' * gcoords
end

# The view records only population columns whose shift can be absorbed into a
# random-effect margin on every row of each subject.
function NE.mu_referencing(m::BRM.BRMNLMEModel)
    refs = m.view.mu_references
    isempty(refs) && return nothing
    design = [zeros(Float64, sum(m.eta_blocks), length(refs))
        for _ in m.view.levels]
    for (j, r) in enumerate(refs), i in eachindex(design)
        design[i][r.subject, j] = r.design[i] / r.eta_scale
    end
    NE.MuReferencing([findfirst(==(r.population), m.theta) for r in refs],
        design)
end

NE.parameter_names(m::BRM.BRMNLMEModel) = BRM._brm_nlme_parameter_names(m)

# ── brm_nlme_fit (src/nlme_fit.jl): one call from a model to named estimates ──

BRM.brm_nlme_estimates(m::BRM.BRMNLMEModel, r::NE.FOCEResult) =
    BRM.brm_nlme_estimates(m, r.theta, r.sigma, r.omega_matrix, r.ebes)
BRM.brm_nlme_estimates(m::BRM.BRMNLMEModel,
        r::Union{NE.SAEMResult,NE.RaggedSAEMResult}, ebes=nothing) =
    BRM.brm_nlme_estimates(m, r.theta, r.sigma, r.omega_matrix, ebes)

# The estimator, refused before any preparation when it is not one of
# NLMEEstimation's.
_fit_estimator_name(::typeof(NE.saem)) = :saem
_fit_estimator_name(::typeof(NE.focei)) = :focei
_fit_estimator_name(::typeof(NE.empirical_bayes)) = :empirical_bayes
_fit_estimator_name(estimator) = throw(ArgumentError(
    "brm_nlme_fit: `$estimator` is not one of NLMEEstimation's estimators saem, " *
    "focei or empirical_bayes (posthoc)"))

# The phases of a fit's progress node; the EBE pass only follows saem.
_fit_phases(name, ebe_kwargs) = merge(
    (lower="Lower to ReactiveKernels", prepare="Prepare NLME model",
     start="Starting point", fit="Estimate ($name)"),
    ebe_kwargs === nothing ? (;) : (ebes="Posthoc EBEs",))

# The model through its two preparation phases: lowering to RK and
# `brm_nlme_model`. A stage `x` has already passed is reused. A `@brm` model's
# completions whose law reads the units' draws are lowered non-centered
# (`BRM._brm_nlme_lowered`).
_fit_lowered(x::BRM.BRMI, phase; groups...) =
    BRM._brm_run_phase(_ -> BRM._brm_nlme_lowered(x; groups...), phase)
_fit_lowered(x::Union{BRM.RKBRMI,BRM.BRMNLMEModel}, phase; groups...) =
    (BRM._brm_reuse_phase!(phase); x)
_fit_lowered(x, phase; groups...) = throw(ArgumentError(
    "brm_nlme_fit: expected a @brm model (BRMI), an RKBRMI or a BRMNLMEModel, " *
    "got $(typeof(x))"))
_fit_model(x::BRM.RKBRMI, phase; ad_backend, shared_point, subject_group,
        nested_groups, shared_groups, unit_partition) = BRM._brm_run_phase(phase) do node
    BRM._brm_nlme_model(x, node;
        ad_backend=ad_backend === nothing ? AutoEnzyme(; mode=Enzyme.Reverse) : ad_backend,
        observation_ad_backend=nothing, shared_point, subject_group, nested_groups,
        shared_groups, unit_partition=something(unit_partition, :subjects))
end
function _fit_model(m::BRM.BRMNLMEModel, phase; ad_backend, shared_point,
        subject_group, nested_groups, shared_groups, unit_partition)
    ad_backend === nothing && shared_point === nothing && subject_group === nothing &&
        isempty(nested_groups) && isempty(shared_groups) && unit_partition === nothing || throw(ArgumentError(
        "brm_nlme_fit: a prepared BRMNLMEModel already fixes its ad_backend, " *
        "shared_point and groupings; pass them to brm_nlme_model instead"))
    BRM._brm_reuse_phase!(phase)
    m
end

_fit_start(m, ::Nothing, ::Nothing) = BRM.brm_nlme_start(m)
# Addressed values over the prior-median start.
_fit_start(m, ::Nothing, inits::NamedTuple) = BRM.brm_nlme_start(m, inits;
    base=first(BRM._brm_nlme_prior_median_point(m)))
_fit_start(m, ::Nothing, inits) = throw(ArgumentError(
    "brm_nlme_fit: `inits` is a NamedTuple keyed by prior address; got $(typeof(inits))"))
_fit_start(m, start, ::Nothing) = _fit_start(m, start)
_fit_start(m, start, inits) = throw(ArgumentError(
    "brm_nlme_fit: give either `start` or `inits`, not both"))
_fit_start(m, u::AbstractVector{<:Real}) = BRM.brm_nlme_start(m, u)
# NLMEEstimation's own start: θ, σ and ω, optionally the subjects' η (one
# column or compact vector per grouping level in `subjects`, all subjects
# without it). Ω is derived from ω when the start does not carry it.
function _fit_start(m, start::NamedTuple)
    if haskey(start, :unit_partition)
        start.unit_partition === m.view.unit_partition &&
            get(start, :subject_levels, nothing) == m.view.subject_levels &&
            get(start, :subject_unit, nothing) == m.view.subject_unit || throw(ArgumentError(
                "brm_nlme_fit: the start's connected-unit partition differs from the model"))
    end
    missing_fields = [k for k in (:theta, :sigma, :omega) if !haskey(start, k)]
    isempty(missing_fields) || throw(ArgumentError(
        "brm_nlme_fit: a start needs NLMEEstimation's population point " *
        "(theta, sigma, omega); missing " * join(missing_fields, ", ")))
    Ω = NE.omega_matrix(NE.nlme_layout(m), start.omega)
    haskey(start, :omega_matrix) || return merge(start, (; omega_matrix=Ω))
    start.omega_matrix ≈ Ω || throw(ArgumentError(
        "brm_nlme_fit: the start's omega_matrix is not the covariance of its omega"))
    start
end
# A fit's population point, warm-starting from its subjects' effects: SAEM's
# final chain states, or FOCE(I)'s EBEs.
_fit_start(m, r::Union{NE.SAEMResult,NE.RaggedSAEMResult}) =
    (; r.theta, r.sigma, r.omega, r.omega_matrix, eta=r.eta,
       subjects=m.view.levels[r.subjects])
_fit_start(m, r::NE.FOCEResult) = (; r.theta, r.sigma, r.omega, r.omega_matrix,
    eta=r.ebes.modes, subjects=m.view.levels[r.ebes.subjects])
_fit_start(m, start) = throw(ArgumentError(
    "brm_nlme_fit: `start` is a full RK packed point, a start returned by " *
    "brm_nlme_start, a NamedTuple (theta, sigma, omega[, eta, subjects]) or an " *
    "NLMEEstimation SAEM or FOCE(I) result; got $(typeof(start)). Address-keyed " *
    "values go in `inits`"))

# A start's `subjects` are grouping levels, as `brm_nlme_start` reports them,
# never indices: an integer-coded grouping column would make the two ambiguous.
function _start_subject_ids(m, own)
    ids = indexin(own, m.view.levels)
    unknown = own[ids .=== nothing]
    isempty(unknown) || throw(ArgumentError(
        "brm_nlme_fit: the start's subjects $(collect(unknown)) are not grouping " *
        "levels of the model; a start names its subjects by grouping level, as " *
        "brm_nlme_start reports them"))
    Int.(ids)
end

# The start's subject effects for the subjects an estimator is asked about
# (all of the model's without `subjects`), found by subject, not position.
_eta_entries(H::AbstractMatrix, positions) = H[:, positions]
_eta_entries(H::AbstractVector, positions) = H[positions]
function _start_eta(m, start, subjects)
    own = get(start, :subjects, nothing)
    if m.view.unit_partition === :connected && own !== nothing &&
            !all(label -> label in m.view.levels, own)
        # Named scientific subjects can initialize a complete unit; a missing
        # member must never silently become a conditioned zero effect.
        positions = Dict(label => i for (i, label) in enumerate(own))
        length(positions) == length(own) || throw(ArgumentError("duplicate start subjects"))
        all(label -> label in m.view.subject_levels, own) || throw(ArgumentError(
            "brm_nlme_fit: the start names an unknown scientific subject"))
        asked = subjects === nothing ? eachindex(m.view.levels) : subjects
        effects = map(asked) do i
            reduce(vcat, map(m.view.unit_members[i]) do s
                label = m.view.subject_levels[s]
                haskey(positions, label) || throw(ArgumentError(
                    "brm_nlme_fit: start is missing subject $(repr(label)) of connected unit $i"))
                value = BRM._brm_nlme_subject_eta(start.eta, positions[label])
                length(value) == length(m.view.subject_ranges[s]) || throw(DimensionMismatch(
                    "brm_nlme_fit: wrong effect width for subject $(repr(label))"))
                value
            end; init=Float64[])
        end
        return BRM._brm_nlme_ragged(m.view) ? effects : reduce(hcat, effects)
    end
    own === nothing && subjects === nothing && return start.eta
    own = own === nothing ? (1:NE.nsubjects(m)) : _start_subject_ids(m, own)
    asked = subjects === nothing ? (1:NE.nsubjects(m)) : subjects
    positions = indexin(asked, own)
    absent = asked[positions .=== nothing]
    isempty(absent) || throw(ArgumentError(
        "brm_nlme_fit: the start carries no subject effects for subjects " *
        "$(collect(absent)); pass `η0` for them, or a start without `eta`"))
    _eta_entries(start.eta, Int.(positions))
end

# The caller's `η0` wins; only without it are the start's effects taken.
_with_eta(m, start, kwargs) = haskey(kwargs, :η0) || !haskey(start, :eta) ?
    values(kwargs) :
    merge((; η0=_start_eta(m, start, get(kwargs, :subjects, nothing))), values(kwargs))

# `ebes` sets saem's follow-up EBE pass: `true` (empirical_bayes defaults),
# `false` (none) or a NamedTuple of empirical_bayes keywords. The SAEM result
# fixes that pass's subjects and warm start. Other estimators take their EBE
# settings directly, so only `true`/`false` (ignored) pass through for them.
_ebe_keywords(::typeof(NE.saem), ebes::Bool) = ebes ? (;) : nothing
function _ebe_keywords(::typeof(NE.saem), ebes::NamedTuple)
    fixed = [k for k in (:subjects, :η0) if haskey(ebes, k)]
    isempty(fixed) || throw(ArgumentError(
        "brm_nlme_fit: `ebes` may not set $(join(fixed, " or ")): saem's result " *
        "fixes the EBE pass's subjects and warm start"))
    ebes
end
_ebe_keywords(::typeof(NE.saem), ebes) = throw(ArgumentError(
    "brm_nlme_fit: `ebes` is true, false or a NamedTuple of empirical_bayes " *
    "keywords; got $(typeof(ebes))"))
_ebe_keywords(estimator, ::Bool) = nothing
_ebe_keywords(estimator, ebes) = throw(ArgumentError(
    "brm_nlme_fit: `ebes` keywords set saem's follow-up EBE pass; `$estimator` " *
    "takes its EBE settings as its own keywords (empirical_bayes's `options`, " *
    "focei's `FOCEOptions(ebe_options=…)`)"))

# Each estimator runs in `phases.fit` and builds its own node there; an
# interrupt is the estimator's to honour (saem and focei return their last
# point, the others raise Treebars' `ProgressInterrupted`). The model's
# preparations on first use inside an estimator (its compact cell gradients)
# report under the estimator's phase (`_estimator_phase`).
_estimator_phase(f, phase) = BRM._brm_enter_phase(phase) do node
    BRM._brm_with_cell_progress(() -> f(node), node)
end
function _fit_run(::typeof(NE.saem), m, start, ebe_kwargs, phases; kwargs...)
    result = _estimator_phase(phases.fit) do node
        NE.saem(m, start.theta, start.sigma, start.omega; progress=node,
            _with_eta(m, start, kwargs)...)
    end
    # SAEM's `eta` are its final chain states; EBEs need a posthoc pass. After
    # an interrupt the pass is skipped, keeping the SAEM result it would raise
    # over.
    ebe = ebe_kwargs === nothing || result.interrupted ||
        BRM._brm_interrupt_requested(phases.ebes) ? nothing :
        _estimator_phase(phases.ebes) do node
            NE.empirical_bayes(m, result.theta, result.sigma, result.omega;
                subjects=result.subjects, η0=result.eta,
                merge((; progress=node), ebe_kwargs)...)
        end
    result, ebe, BRM.brm_nlme_estimates(m, result, ebe)
end
function _fit_run(::typeof(NE.focei), m, start, _ebes, phases; kwargs...)
    result = _estimator_phase(phases.fit) do node
        NE.focei(m, start.theta, start.sigma, start.omega; progress=node, kwargs...)
    end
    result, result.ebes, BRM.brm_nlme_estimates(m, result)
end
function _fit_run(::typeof(NE.empirical_bayes), m, start, _ebes, phases; kwargs...)
    result = _estimator_phase(phases.fit) do node
        NE.empirical_bayes(m, start.theta, start.sigma, start.omega; progress=node,
            _with_eta(m, start, kwargs)...)
    end
    result, result, BRM.brm_nlme_estimates(m, start.theta, start.sigma,
        start.omega_matrix, result)
end

# Full RK packed draws at fixed population values (src/nlme_two_stage.jl): the
# population point with Ω's covariance coordinates mapped from ω, and each
# unit's standardized coordinates column by column (one column per draw, the
# orientation of `rk_restore_draws`). A unit problem's `z` (`η = C z`,
# `C = chol(Ω)`) is BRM's own packed subject coordinate under that mapping.
function BRM.brm_nlme_draws(m::BRM.BRMNLMEModel, θ, σ, ω, unit_draws)
    n = NE.nsubjects(m)
    length(unit_draws) == n || throw(DimensionMismatch(
        "brm_nlme_draws: $(length(unit_draws)) units' draws for $n units"))
    S = size(first(unit_draws), 2)
    base = _prior_omega_map(m, θ, σ, ω).mapped
    draws = repeat(base, 1, S)
    for (i, Z) in enumerate(unit_draws)
        block = m.view.subject_coordinates[i]
        size(Z) == (length(block), S) || throw(DimensionMismatch(
            "brm_nlme_draws: unit $i gave a $(size(Z, 1)) × $(size(Z, 2)) draw " *
            "matrix; expected $(length(block)) × $S (dimension × draws), the same " *
            "draw count for every unit"))
        draws[block, :] .= Z
    end
    draws
end

function BRM.brm_two_stage_fit(sampler, x; minibatch_size=nothing, options=nothing,
        threads::Integer=Threads.nthreads(), stage1=nothing, kwargs...)
    threads >= 1 || throw(ArgumentError("brm_two_stage_fit: `threads` must be at least 1"))
    options !== nothing && minibatch_size !== nothing && throw(ArgumentError(
        "brm_two_stage_fit: pass `minibatch_size` or a whole `options`, not both"))
    stage1 !== nothing && (options !== nothing || minibatch_size !== nothing ||
        !isempty(kwargs)) && throw(ArgumentError(
        "brm_two_stage_fit: a given `stage1` fit is reused as it is; pass its " *
        "SAEM settings to brm_nlme_fit instead, not both"))
    if stage1 === nothing
        options = something(options, minibatch_size === nothing ? NE.SAEMOptions() :
            NE.SAEMOptions(minibatch_size=minibatch_size))
        stage1 = BRM.brm_nlme_fit(x, NE.saem; ebes=false, options, kwargs...)
        # Keep the estimates of a run the user stopped, but do not go on with
        # them. A caller who wants the units there passes this `stage1` back.
        if stage1.result.interrupted
            @warn "brm_two_stage_fit: stage 1 was interrupted, so no unit is sampled; " *
                "`stage1` holds its last estimates (pass it as `stage1=` to sample the " *
                "units there)"
            return (; draws=nothing, coordinates=stage1.model.view.coordinates,
                units=nothing, unit_draws=nothing, stage1)
        end
    end
    m, result = stage1.model, stage1.result
    θ, σ, ω = result.theta, result.sigma, result.omega
    Ω = NE.omega_matrix(NE.nlme_layout(m), ω)
    n = NE.nsubjects(m)
    units = [BRM.brm_nlme_unit_problem(m, i, θ, σ, Ω) for i in 1:n]
    unit_draws = Vector{Matrix{Float64}}(undef, n)
    # `threads` tasks drain a shared queue of units; each model call takes its
    # own evaluator from the model's pool (`BRM._brm_nlme_with_evaluator`). A
    # failing sampler surfaces through `wait` as a TaskFailedException. A nested
    # model without subject cells evaluates its units through its one
    # whole-model sampler, so it keeps one task.
    ntasks = m.cell_gradient === nothing ? 1 : min(threads, n)
    queue = Channel{Int}(n)
    foreach(i -> put!(queue, i), 1:n)
    close(queue)
    tasks = map(1:ntasks) do _
        Threads.@spawn for i in queue
            unit_draws[i] = Matrix{Float64}(sampler(units[i]))
        end
    end
    foreach(wait, tasks)
    (; draws=BRM.brm_nlme_draws(m, θ, σ, ω, unit_draws),
       coordinates=m.view.coordinates, units, unit_draws, stage1)
end

function BRM.brm_nlme_fit(x, estimator; start=nothing, inits=nothing, ebes=true,
        ad_backend=nothing, shared_point=nothing, subject_group=nothing,
        nested_groups=NamedTuple(), shared_groups=(), unit_partition=nothing, progress=nothing, kwargs...)
    name = _fit_estimator_name(estimator)
    ebe_kwargs = _ebe_keywords(estimator, ebes) # refuse a bad `ebes` before fitting
    BRM._brm_with_progress(progress; description="BRM NLME fit") do node
        BRM._brm_with_phases(node, _fit_phases(name, ebe_kwargs)) do phases
            model = _fit_model(_fit_lowered(x, phases.lower; subject_group,
                    nested_groups, shared_groups, unit_partition), phases.prepare;
                ad_backend, shared_point, subject_group, nested_groups, shared_groups, unit_partition)
            s = BRM._brm_run_phase(_ -> _fit_start(model, start, inits), phases.start)
            result, ebe, estimates = _fit_run(estimator, model, s, ebe_kwargs, phases;
                kwargs...)
            (; estimates, result, ebes=ebe, start=s, model)
        end
    end
end

end
