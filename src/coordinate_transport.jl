# src/coordinate_transport.jl — the cross-backend coordinate transport.
#
# One BRMI lowers to an `RKBRMI` and an `SBBRMI` whose sampled coordinates live
# in different namespaces and shapes (RK `b_<g>.z.<level>.<margin>`
# versus Stan `<binding>_z_flat.<margin + K(level-1)>`, RK `pop_mu.beta_pop.2`
# versus Stan `pop_mu_beta_pop.2`). Both emitters already know what every declaration
# means, so the correspondence is built from their records instead of from the
# names: the RK emitter files one semantic record per sampled declaration it can
# address (`_rk_coordinate_record!`, threaded through `_rk_emit_ast`), and the
# SB side is read from its own binding metadata, random-effect blocks and
# descriptor carriers. The two inventories join on semantic addresses —
# predictor and coefficient label, grouping level and margin — and the result
# must be a bijection over BOTH coordinate lists. Anything either side cannot
# address is refused by name; nothing is matched by position or dimension. The
# one spelling rule is StanBlocks' own submodel naming: a provider declaration
# `<target>.<path>` pairs only with an SB output the same `<target>`
# declaration owns, named `<target>_<path>`.

"""
    BRMCoordinateTransportError <: Exception

A known boundary of the semantic [`brm_coordinate_transport`](@ref).
`reason` is `:unsupported_coverage` when the semantic inventory does not cover
the model, or `:parameterization_mismatch` when a known correspondence is not
one of the transport's relations (for example, exact-total blocks or a
reordered correlation factor). `message::String` retains the diagnostic
rendered by `showerror`.

Neither reason returns a partial map or permits a matched timing comparison.
Other failures, including invalid inputs and failed physical checks, propagate
normally; do not classify arbitrary exceptions as missing transport coverage.
"""
struct BRMCoordinateTransportError <: Exception
    reason::Symbol
    message::String
end

Base.showerror(io::IO, err::BRMCoordinateTransportError) = print(io, err.message)
_brm_transport_error(reason, message) = throw(BRMCoordinateTransportError(reason, message))

_rk_coordinate_record!(::Nothing, record) = nothing
_rk_coordinate_record!(records::AbstractVector, record) = (push!(records, record); nothing)

# A declaration whose coordinates are hyperparameters, except those of its
# locals `draws`, for a term or factor without a record of its own kind. Only
# `brm_hyperparameters` reads it; the ordinary inventory leaves it out.
_rk_hyper_block_record!(records, declaration, draws) =
    _rk_coordinate_record!(records, (; kind=:hyper_block, declaration, draws))
const _RK_AUXILIARY_RECORD_KINDS = (:term_start, :hyper_block)

# The program names a record's declarations live under: scalar `c`, block
# `b_g` of `b_g.z`, component `pop_x` of `pop_x.beta_pop`, submodel target `t`
# of `t.<path>`.
const _RK_RECORD_DECLARATION_FIELDS =
    (:declaration, :scale, :scales, :z, :L, :mixing, :target, :beta_declaration)
_rk_record_root(name::Symbol) = Symbol(first(split(String(name), '.')))
_rk_record_roots!(roots, ::Nothing) = roots
_rk_record_roots!(roots, name::Symbol) = push!(roots, _rk_record_root(name))
_rk_record_roots!(roots, names::Tuple) =
    (foreach(name -> _rk_record_roots!(roots, name), names); roots)
_rk_record_roots(record) = foldl(_RK_RECORD_DECLARATION_FIELDS; init=Set{Symbol}()) do roots, field
    _rk_record_roots!(roots, get(record, field, nothing))
end

# A coefficient under a joint R2D2M2 budget is left out of the ordinary
# inventory. Adaptive centring reads its slot for random-effect locations, and
# the coordinate transport pairs it (`_rk_transport_records`).
_rk_population_record!(records, paired, record) =
    _rk_coordinate_record!(records, paired ? record : (; record..., adaptive_only=true))

# Multi-membership and joint R2D2M2 records are left out of the ordinary
# inventory. A whole-predictor residual block is part of it.
const _RK_ADAPTIVE_RECORD_KINDS = (:mm_ranef, :r2d2_ranef)
_rk_strip_adaptive_records!(records) =
    filter!(r -> !get(r, :adaptive_only, false) &&
        (!(r.kind in _RK_ADAPTIVE_RECORD_KINDS) || get(r, :residual, false)), records)

_rk_coordinate_records(plan::Union{_RKStructuralPlan,_RKValuePlan};
        term_starts=false, adaptive=false) =
    _rk_select_records!(last(_rk_emit_with_records(plan)); term_starts, adaptive)
# A backend's inventory is its plan's, emitted once (`_BRMPreparedSlot`); each
# call gets its own vector to filter. Neither specializes on the backend, so
# every model reuses one compilation (snag `brm-methods-spec-39436695`).
Base.@nospecializeinfer _rk_coordinate_records(@nospecialize(rk::RKBRMI);
        term_starts=false, adaptive=false) =
    _rk_select_records!(_rk_fitted_records!(copy(_rk_once!(_rk_complete_records, rk.plan,
        rk.prepared.coordinates)), rk); term_starts, adaptive)
# A plan's inventory holds every sampled declaration of the program. The ones
# RKPPL's activity analysis left out of the layout are generated quantities.
# A fitted declaration can have zero coordinates, as for the contrasts of a
# one-level factor. Keep its record so named estimates can report the term.
# The layout names a completion's free and grouped entries separately. A
# fitted set of shares need not put the free entries in the sampler.
Base.@nospecializeinfer function _rk_fitted_records!(records, @nospecialize(rk::RKBRMI))
    roots = Set{Symbol}()
    parts = Set{Symbol}()
    for parameter in _rk_layout_parameters(rk)
        path = parameter.path
        push!(roots, first(path))
        length(path) == 2 && push!(parts, Symbol(path[1], ".", path[2]))
    end
    filter!(records) do record
        record.kind === :missing_value ? record.declaration in parts :
            _rk_record_in_layout(record, roots)
    end
end
function _rk_record_in_layout(record, fitted)
    roots = _rk_record_roots(record)
    isempty(roots) || !isdisjoint(roots, fitted)
end
_rk_complete_records(plan) = _rk_coordinate_records(plan; term_starts=true, adaptive=true)
# The records the transport pairs: the ordinary inventory, and the blocks and
# coefficients whose scales a shared R2D2M2 budget allocates.
_rk_transport_records(rk) =
    filter!(r -> r.kind !== :mm_ranef, _rk_coordinate_records(rk; adaptive=true))
_rk_coordinate_records(plan; term_starts=false, adaptive=false) =
    _brm_transport_error(:unsupported_coverage,
    "brm_coordinate_transport: an RK plan of kind `$(nameof(typeof(plan)))` has " *
    "no cross-backend coordinate inventory")

function _rk_select_records!(records; term_starts, adaptive)
    term_starts || filter!(r -> !(r.kind in _RK_AUXILIARY_RECORD_KINDS), records)
    adaptive || _rk_strip_adaptive_records!(records)
    records
end

# A plan's emitted program and its complete coordinate inventory, from one
# emission; `nothing` for a plan with no inventory.
function _rk_emit_with_records(plan::Union{_RKStructuralPlan,_RKValuePlan})
    records = Any[]
    _rk_emit_ast(plan; coordinates=records), records
end
_rk_emit_with_records(plan) = (_rk_emit_ast(plan), nothing)

# A backend whose inventory came from an emission already made.
Base.@nospecializeinfer _rk_seed_coordinate_records!(@nospecialize(rk::RKBRMI), ::Nothing) = rk
Base.@nospecializeinfer _rk_seed_coordinate_records!(@nospecialize(rk::RKBRMI), records) =
    (_rk_once!(identity, records, rk.prepared.coordinates); rk)

# The levels of a random-effect record's grouping, the rows of its
# standardized draws `z`. A joined `|ID|` block's levels are its columns'
# joint levels. A frozen replay (`RKBRMI(brmi, state)`, `reprocess`) lays out a
# block none of whose columns it resamples by the training's fitted level
# table, which can hold levels the replayed rows lack, so its rows are read
# from that table and not from the replayed column. A component call's block is
# read through its call's plan alone (`(; plan)`, in the coordinate transport and
# `brm_start`), which holds no such table.
_rk_levels_replay(@nospecialize(rk::RKBRMI)) = rk.fitted
_rk_levels_replay(_) = nothing
Base.@nospecializeinfer function _rk_ranef_record_levels(@nospecialize(rk), record)
    columns = haskey(record, :joint_columns) ? Tuple(record.joint_columns) : (record.group,)
    replay = _rk_levels_replay(rk)
    if replay !== nothing && !any(c -> c in replay.resample, columns)
        fitted = [get(replay.state.fits, (:levels, c), nothing) for c in columns]
        all(!isnothing, fitted) && return haskey(record, :joint_columns) ?
            _rk_grouping_levels(brm_joint_fit_levels(fitted...)) : collect(only(fitted))
    end
    # Else the levels are fitted from the columns' fit-role copies, which hold the
    # training values on a `reprocess` replay, and the replayed ones of a column
    # it resamples.
    # This can also be a member or a (plan=...,) tuple. A dynamic getproperty
    # here would specialize on each backend even in this shared method.
    fit_columns = _rk_fit_role_columns(getfield(rk, :plan), columns)
    _rk_grouping_levels(haskey(record, :joint_columns) ?
        brm_joint_fit_levels(fit_columns...) : only(fit_columns))
end

# The values `columns` are fitted from: their fit-role copies where the plan
# registered them (`_rk_fit_twin!`), else their own.
function _rk_fit_role_columns(plan, columns)
    regression = _rk_regression(plan)
    sources = _rk_fit_sources(regression.derived)
    [haskey(sources, c) ? regression.columns[sources[c]] : plan.columns[c] for c in columns]
end

# Implemented by `BayesianRegressionModelsReactiveKernelsExt`: the built
# layout's parameters, coordinate names, zero-length declarations, each
# coordinate's layout transform, the constrained lower bound of a `:floored`
# one, every bounded coordinate's constrained `(lower, upper)` bounds, and the
# named constrained values at a point.
function _rk_layout_parameters end
function _rk_layout_coordinate_names end
function _rk_layout_empty_declarations end
function _rk_layout_coordinate_transforms end
function _rk_layout_coordinate_floors end
function _rk_layout_coordinate_bounds end
function _rk_constrained_values end

"""
    BRMCoordinatePair

One sampled coordinate shared by an [`RKBRMI`](@ref) and an [`SBBRMI`](@ref)
of the same [`BRMI`](@ref):

- `address` — the semantic address both backends agree on, e.g.
  `(; kind=:population, predictor=:mu, coefficient=:x)` or
  `(; kind=:ranef_z, group=:subject, id=:effect, level=3, margin=(:mu, :x))`,
  or a Student-t block's per-level weight `(; kind=:ranef_mixing, …, level=3)`.
  An `sd(...) ~ r2d2(...)` budget has its `R2` at `(; kind=:ranef_r2, …, margins)`,
  its shares at `(; kind=:ranef_shares, …, margins, index)` and each reference
  scale it samples at `(; kind=:ranef_reference, …, margin)`;
- `rk` / `stan` — the RK layout coordinate name and the Stan unconstrained
  parameter name;
- `rk_declaration` / `rk_index` — the RK declaration's complete scope path
  (e.g. `pop_mu.beta_pop`) and the element of its
  constrained value that the coordinate parameterizes;
- `relation` — how the constrained values correspond: `:identity` (equal),
  `:exp` (the RK value is `exp` of the Stan value, e.g. a random-intercept
  scale against Stan's `log_scale`), `:cholesky` (a correlation-factor
  coordinate; the whole factors are compared, see
  [`brm_check_coordinate_transport`](@ref)), `:simplex` (one free
  coordinate of a simplex block; see below), `:centered` (one standardized
  draw of a centered random-effect block; see below), or `:shares` (one
  coordinate of a `T::shares(total)` cell latent: the same coordinate on both
  sides, whose latent's values are compared cell by cell), or
  `:grouped_shares` (one coordinate of the grouped entries of a
  `mi(x)::shares(total, rows)` completion: the same coordinate on both sides,
  whose missing entries are compared), or `:completion` (one standardized
  draw `z` of a non-centered missing-value completion against the Stan entry
  `s = location + scale * z` of the same position; see below),
  `:bounded_completion` (the same support-unconstrained coordinate on both
  sides, with the computed value compared: `lower + exp(z)`, or the support
  transform of a non-centered completion law with no location and scale), or
  `:car_separated` (one coordinate of a `car(...)` field lowered by its unit
  border separator, `RKBRMI(brmi; car_units)`: a shared or unit draw on RK
  against one area of Stan's field; see below);
- `stan_value` — the Stan constrained parameter name holding the physical
  value this coordinate parameterizes. It equals `stan` except inside a Stan
  array of vectors or matrices, whose unconstrained values BridgeStan stores array-major
  while `param_unc_names` lists the same block first-index-fastest, so the
  name at a position can belong to another element.

In the `:identity`, `:exp`, `:cholesky`, `:simplex`, `:shares`,
`:grouped_shares` and `:bounded_completion` relations the two
UNCONSTRAINED values are equal, so those coordinates move by a permutation. A
`:simplex` block samples Stan's simplex transform on both sides (ReactiveKernelsPPL
0.1.377 and later; Stan 2.37 and later): the softmax of the isometric
sum-to-zero map of its `K-1` free coordinates. Its `j`-th RK and Stan
coordinates are equal, and the whole simplex is compared through
[`BRMCoordinateTransport`](@ref)`.simplexes`.
A `:centered` pair joins RK's standardized draw `z` of one (level, margin) with
the effect `b` of the same (level, margin) that a centered SB block
(`centered_groups`) samples. At each point `b = diag(tau) * L * z` per level
(times `sqrt(w)` of the level's mixing weight for a Student-t block), with that
point's scales `tau`, correlation factor `L` and weights, so the block moves
through the map recorded in [`BRMCoordinateTransport`](@ref)`.centered`.
A `:completion` pair joins RK's standardized draw `z` of one missing entry
(`RKBRMI(brmi; completions = :noncentered)`) with Stan's unconstrained entry of
the same position, `s = location + scale * z` at that point's location and
scale (the value under `Normal`, its log under `LogNormal`), so the part moves
through the map recorded in [`BRMCoordinateTransport`](@ref)`.completions`.
A `:car_separated` pair joins one of RK's standardized draws of a separated
field (its shared draws `w`, then each unit's draws `z_u`) with one area of
Stan's field `phi` (graph order), as block positions only: the whole field
moves through the exact linear map the separation defines,
`phi = vcat((F w)[x_phi], phi_I_1, …)[restore]` with each unit's interior
from its draws and shared values (`t.fields`).
"""
struct BRMCoordinatePair
    address::NamedTuple
    rk::Symbol
    stan::String
    rk_declaration::Symbol
    rk_index::Tuple
    relation::Symbol
    stan_value::String
end

BRMCoordinatePair(address, rk, stan, rk_declaration, rk_index, relation) =
    BRMCoordinatePair(address, rk, stan, rk_declaration, rk_index, relation, stan)

# Implemented by `BayesianRegressionModelsReactiveKernelsEnzymeExt`: a reverse
# pullback of named graph values, `(u, cotangents) -> gradient`, with one
# cotangent per name shaped as its value.
function _rk_value_pullback end

# The locations and scales of a transport's standardized completions: one
# prepared value query reads them at an RK point, and their reverse pullback
# (reverse-mode Enzyme, prepared on first use) moves cotangents back to it.
struct _BRMCompletionLaws{R,F}
    rk::R
    names::Tuple{Vararg{Symbol}}
    read::F
    pullback::Base.RefValue{Any}
end

function _BRMCompletionLaws(rk::RKBRMI, blocks)
    names = Tuple(unique(Iterators.flatten((b.location, b.scale) for b in blocks)))
    _BRMCompletionLaws(rk, names, _rk_value_reader(rk, names), Ref{Any}(nothing))
end

function _brm_completion_pullback(laws::_BRMCompletionLaws, u, cotangents)
    laws.pullback[] === nothing &&
        (laws.pullback[] = _rk_value_pullback(laws.rk, laws.names, u))
    laws.pullback[](u, Tuple(cotangents[name] for name in laws.names))
end

"""
    BRMCoordinateTransport

The validated coordinate correspondence returned by
[`brm_coordinate_transport`](@ref). `rk_names` and `stan_names` are the two
complete coordinate lists, `pairs` holds one [`BRMCoordinatePair`](@ref) per
coordinate in RK order, and `permutation` matches positions:
`stan_names[i]` is paired with `rk_names[permutation[i]]`. `correlations` lists
each paired correlation factor (`rk_declaration`, `stan_carrier`, dimension
`K`) for the whole-factor physical check. A random-effect factor also carries
its `group`, `id` and ordered predictor/coefficient `margins`; one stratum's
factor of a stratified `gr(g, by = b)` block adds `by`, the `stratum` label,
its slice `rk_index` of the RK declaration and its index `stan_index` into the
Stan carrier's array. A factor declared by a submodel provider carries its
`target` and `declaration`.

`simplexes` lists each `:simplex` block for the whole-simplex physical check:
its semantic `address`, `rk_declaration` (and `column`, for one simplex column
of a two-axis RK declaration), `stan_carrier`, simplex length `K`, and its
`K-1` free coordinates `rk` / `stan` with their `rk_positions` /
`stan_positions`, in element order. Both backends sample
the same simplex transform, with the same log-Jacobian
`sum(log, x) + log(K) / 2`, so a simplex adds nothing to `logdensity_offset`.

`centered` lists each centered SB random-effect block: its `group`, `id`,
ordered `margins`, SB `binding` and effect carrier `stan_carrier`, margin
count `K`, level count `G`, the RK coordinates of its scales (`rk_scales`, one
per sampled margin `scale_margins`, log scales), of its correlation factor
(`rk_cholesky`, empty for `K == 1` or a known correlation) and, for a
Student-t block, of its mixing weights (`rk_mixing`, one per SB level, log
weights; empty otherwise), the known values (`known_scales`, `nothing` at a
sampled margin, and the known Cholesky factor `known_L` or `nothing`;
`sd(...) = value`, `cor(:, ID) = R`, which enter the map as constants), and the
`K × G` matrices `rk` / `stan` of standardized-draw and effect coordinates by
(margin, SB level), with their positions (`scale_positions`,
`cholesky_positions`, `mixing_positions`, `rk_positions`, `stan_positions`).
`stan_values` names each effect's constrained Stan value. The block's density
offset depends on the point: at transported points the RK log density equals
Stan's plus `logdensity_offset` plus `G * log(det(diag(tau) * L))` per
centered block (plus `K/2 * sum(log, w)` for a Student-t block), the
log-Jacobian of `z -> b`; use
[`brm_stan_logdensity_to_rk`](@ref). Reading `logdensity_offset` from a
transport with a centered block is an error naming that function.

`completions` lists each standardized missing-value completion part (an
`RKBRMI(brmi; completions = :noncentered)` completion, or the free entries of
its `mi(x)::shares(total, rows)`): its `target` column, RK draw declaration
`rk_declaration`, SB entries `stan_carrier`, `law` (`Normal` or `LogNormal`),
the scoped RK names of its `location`, `scale` and `value`, and its RK draws
`rk` / SB entries `stan` with their positions. At each point SB's
unconstrained entries are `s = location .+ scale .* z` (the values under
`Normal`, their logs under `LogNormal`) with that point's location and scale,
which RK computes and may read any coordinate; at transported points the RK
log density equals Stan's plus the log-Jacobian `sum(log, scale)` over the
part's entries.

`fields` lists each `car(...)` field lowered by its unit border separator
(`RKBRMI(brmi; car_units)`): its `address`, area column `area`, RK
declaration `rk_declaration` and field value `value`, its separation, and
the RK coordinates `rk` (the shared coordinates, then each unit's draws) and
Stan field entries `stan` (graph order) with their positions. Points move
through the separation's linear map and its inverse, gradients through its
transpose; the map's log-Jacobian is constant and in `logdensity_offset`,
which adds, per field, `-(n/2) log(2π) + Σ_c (log(0.001 n_c) + log(2π)/2)`
over its components of `n_c` areas, `n` its unit draws and components with a
separator (RK's draws and component totals are standard normals whose unit
terms cancel the differences' densities, Stan's field the unnormalized ICAR
with a normalized `Normal(0, 0.001 n_c)` per component sum).

With no centered block, standardized completion or separated field,
`stan_u == rk_u[permutation]` for points and gradients alike
([`brm_rk_to_stan`](@ref), [`brm_stan_to_rk`](@ref)). Each sampled
whole-predictor R2D2 total scale adds `log(2)` to `logdensity_offset`
for RK's normalized half-normal prior. Fixed totals add nothing. Each scalar
`x ~ Horseshoe(...)` adds `2 log(2)`: RK's `HalfCauchy` priors on its local and
global scales are normalized on the positive half-line, while Stan's
`cauchy(0, s)` with `lower=0` keeps the density of the whole line, half as large.
For the same reason a predictor's `effect(mu, x) ~ Horseshoe(...)` coefficients add
`log(2)` for each one's local scale and `log(2)` for the global scale they share.
With a centered block, completion or field, points and gradients move differently:
use [`brm_rk_point_to_stan`](@ref), [`brm_stan_point_to_rk`](@ref),
[`brm_stan_gradient_to_rk`](@ref) and [`brm_stan_logdensity_to_rk`](@ref).
"""
struct BRMCoordinateTransport
    rk_names::Vector{Symbol}
    stan_names::Vector{String}
    pairs::Vector{BRMCoordinatePair}
    permutation::Vector{Int}
    correlations::Vector{NamedTuple}
    simplexes::Vector{NamedTuple}
    logdensity_offset::Float64
    centered::Vector{NamedTuple}
    completions::Vector{NamedTuple}
    completion_laws::Union{Nothing,_BRMCompletionLaws}
    fields::Vector{NamedTuple}
end

# A transport without centered, completion or separated-field blocks is a pure
# permutation.
BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations) =
    BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations,
        NamedTuple[], 0.0)
BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations,
        simplexes, logdensity_offset) =
    BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations,
        simplexes, logdensity_offset, NamedTuple[])
BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations,
        simplexes, logdensity_offset, centered) =
    BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations,
        simplexes, logdensity_offset, centered, NamedTuple[], nothing)
BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations,
        simplexes, logdensity_offset, centered, completions, completion_laws) =
    BRMCoordinateTransport(rk_names, stan_names, pairs, permutation, correlations,
        simplexes, logdensity_offset, centered, completions, completion_laws,
        NamedTuple[])

# A centered block's or standardized completion's density offset depends on
# the point, so the constant field alone would silently mis-state it.
function Base.getproperty(t::BRMCoordinateTransport, field::Symbol)
    if field === :logdensity_offset
        centered, completions = getfield(t, :centered), getfield(t, :completions)
        isempty(centered) && isempty(completions) || error(
            "BRMCoordinateTransport: this transport maps $(length(centered)) " *
            "centered random-effect block(s) and $(length(completions)) standardized " *
            "completion(s), whose log-density offset depends on the point. Use " *
            "`brm_stan_logdensity_to_rk(transport, rk_u, stan_value)`.")
    end
    getfield(t, field)
end

Base.length(t::BRMCoordinateTransport) = length(t.pairs)
Base.show(io::IO, t::BRMCoordinateTransport) = print(io,
    "BRMCoordinateTransport(", length(t.pairs), " coordinates, ",
    length(t.correlations), " correlation factors, ",
    length(t.simplexes), " simplexes",
    isempty(t.centered) ? "" : ", $(length(t.centered)) centered blocks",
    isempty(t.completions) ? "" : ", $(length(t.completions)) standardized completions",
    isempty(t.fields) ? "" : ", $(length(t.fields)) separated car fields", ")")

"""
    brm_coordinate_transport(rk::RKBRMI, sb::SBBRMI, stan_names) -> BRMCoordinateTransport

Pair every sampled coordinate of `rk` (its built layout's `coordinate_names`)
with exactly one unconstrained Stan coordinate of `sb`. `stan_names` is the
compiled model's `BridgeStan.param_unc_names(model)`, in its order. Both
backends must come from the same [`BRMI`](@ref).

The correspondence is semantic. Population coefficients pair by predictor and
coefficient label; categorical coefficients by their fitted level; scalar
parameters by their authored name; random-effect blocks by grouping column and
`|ID|`, with scales by margin, standardized draws by (grouping level, margin)
and correlation-factor coordinates in Stan's packing. A categorical slope's
margin is identified by its predictor, factor column and fitted level value.
Its grouping level is a separate axis. A grouped
`levels × margins` RK draw matrix therefore reaches Stan's flat
`margin + K(level - 1)` vector through the level and margin labels, never
through matching dimensions.

Covered in this version: scalar parameters, a scalar `x ~ Horseshoe(...)` (its
standardized draw and its own local and global scales: RK `x.raw`, `x.lambda`
and `x.tau` with Stan `x_raw`, `x_lambda` and `x_tau`), a predictor's
`effect(mu, x) ~ Horseshoe(...)` coefficients at model scope (each one's
standardized draw and local scale, and the global scale they share),
vector parameters (a response's
`OrderedLogistic` cutpoints and `Ordinal` cumulative or stopping-ratio
thresholds, element by element under the shared ordered or unconstrained
transform, and authored `Dirichlet` simplexes as `:simplex` blocks; all keep
their declaration name on both backends), `Ordinal` per-threshold
coefficients by (stage, term), ordinary and whole-predictor R2D2 population
coefficients (including shared-design and separate categorical blocks),
plain random-effect blocks (`(1 | g)`, `(0 + x | g)`, `(1 + x | g)`,
`(… | id | g)`) with sampled scales, non-centered or centered on the SB side
(see below), whole-predictor R2D2 budgets and their residual group blocks
(the scales derive from the budget and have no coordinates of their own),
blocks scaled by `sd(:, id) ~ r2d2(...)` or a margin's own
`sd(lp, id) ~ r2d2(...)` (each budget's `R2`, its shares as a `:simplex` block,
the reference scales BRM samples and the scale of a margin no statement
addresses, by margin) with the population coefficients and contrasts that
`include=` adds to the budget,
stratified blocks `gr(g, by = b)` (each stratum's scales by
margin and its correlation factor, by the `b` level; the standardized draws by
(level of `g`, margin)), ungrouped HSGP terms
(isotropic or per-axis length scales, marginal scale and basis weights, paired
by their formula axes and parameter roles), grouped HSGP terms
`hsgp(x...; by = g)` (the length scale and amplitude, or a hyper-predicted
one's intercept, level-effect scale and level effects by level label; a
`multigroup((x, y))` term's own spatial scale; the standardized weights by
level label and basis function, or by inducing point and basis function for
`cor = multigroup((x, y), …)`; a level correlation `cor = Omega` and the
declared inputs of `multigroup` pair as their own declarations), monotonic `mo`/`mo1` terms (the
coefficient as a population coefficient, the increments as a `:simplex`
block), and the declarations a downstream submodel provider scopes under its
target (`_rk_submodel_rhs!` / `_sb_submodel_rhs!`). A plain or stratified
random-effect block declared inside a function-style component call
(`kin ~ kinetics(x, unit)` with `(1 | p | unit)` in its body) pairs as at model
scope, by that call's own grouping levels and margins: RK `kin.<block>.z`
with Stan `kin_<block>_z_flat`, its semantic addresses carrying
`scope = (:kin,)` (a tuple path for nested calls), so repeated calls over equal
labels stay apart. An HSGP term (ungrouped or grouped by `by = g`) declared
inside a function-style component call pairs by call scope, parameter role and
level label the same way. A member of a component repeated over records
(`for entry in records; blocks[entry.id] ~ component(entry); end`) pairs its
population coefficients by the member's key and coefficient label, with
`scope = (:blocks, key)` in their semantic addresses. A member's HSGP terms
(ungrouped and grouped by `by = entry.g`) pair by member key, parameter role,
level label and basis position, including unequal member group counts, unequal
basis counts, known or computed scales, and members without the term beside
members that declare it. A member's own random-effect block pairs by
member key, grouping level and margin, including scales and Student-t mixing
weights. Unequal member group counts, known scales and known correlations
are supported. Stratified member blocks and sampled member correlation
factors still require backend lowering support. A provider declaration
`<target>.<path>` pairs with the sampled SB output that the same `<target>`
declaration owns under StanBlocks' submodel name `<target>_<path>` (path
segments joined by `_`), element by element; a simplex declaration pairs as a
`:simplex` block and an LKJ Cholesky factor as a correlation factor. Name both
providers' declarations identically for this pairing. Missing-value completions
pair RK `<column>.y_mis.<i>` with Stan `<column>_y_mis.<i>` when the completed
column feeds a downstream likelihood. A completion RK samples non-centered
(`RKBRMI(brmi; completions = :noncentered)`, a `Normal` or `LogNormal` law,
and the free entries of `mi(x)::shares(total, rows)`) samples standard normal
draws `<column>.z_mis.<i>` (`<column>.z_free.<i>`) where Stan samples the
entries `<column>_y_mis.<i>` (`<column>_y_free.<i>`): each draw pairs with the
entry of the same position as a `:completion` pair, and the part moves through
`s = location .+ scale .* z` on Stan's unconstrained entries, with the
location and scale RK computes at the point (`t.completions`); they may read
any coordinate. A `car(...)` field pairs its scale and mixing share as
scalars and its structured and unstructured parts area by area; lowered by
its unit border separator (`RKBRMI(brmi; car_units)`), its shared and unit
draws pair with Stan's areas as block positions (`:car_separated`), and the
field moves through the separation's exact linear map (`t.fields`). Any
coordinate outside
that coverage — on either side — is an error naming it; there is no partial
transport. An `SBBRMI` built with exact total-effect blocks has no sampled
counterpart for the absorbed coordinates; build it with `total_groups=()` for
this comparison.

A block in `centered_groups` samples the effects `b` themselves, with
`diag(tau) * L` as their covariance factor, while RK samples standardized
draws `z`. Its effects pair with RK's draws by (level, margin) as `:centered`
pairs, its scales and correlation factor pair as for a non-centered block, and
the block moves through the exact per-point map `b = diag(tau) * L * z`, using
that point's `tau` and `L` (`t.centered`). A centered Student-t block's mixing
weights pair by level label as for a non-centered one, and its map is
`b = sqrt(w) * diag(tau) * L * z` per level. Its SB margins must be in RK's
margin order.

Every non-centered, non-completion pair has equal unconstrained values on both
sides (a simplex's included: both backends sample Stan's simplex transform),
and the log-Jacobian of each backend's transform is evaluated at the same
physical point. Without centered, completion or separated-field blocks, points
and gradients move by the same permutation
([`brm_rk_to_stan`](@ref), [`brm_stan_to_rk`](@ref)). With them, use
[`brm_rk_point_to_stan`](@ref),
[`brm_stan_point_to_rk`](@ref) and [`brm_stan_gradient_to_rk`](@ref), and move
the Stan density with [`brm_stan_logdensity_to_rk`](@ref). Confirm the
physical agreement at concrete points with
[`brm_check_coordinate_transport`](@ref).

To save the fit's coordinates, pass `rk = RKBRMI(brmi)` to
`BayesianRegressionModels.emit_rk_artifact(rk; case_id)`. For an already
retained artifact build, use `RKBRMI(brmi, artifact.plan, built)`
with the original `brmi`, artifact plan and `built = build_kernel(bound)`.
That constructor wraps the exact values without translating or building again.
Use the full fit for coordinate transport. Known coverage boundaries
and incompatible parameterizations throw [`BRMCoordinateTransportError`](@ref)
with distinct `reason` values; other failures propagate normally.
"""
function brm_coordinate_transport(rk::RKBRMI, sb::SBBRMI, stan_names::AbstractVector)
    parent(rk) === parent(sb) || error(
        "brm_coordinate_transport: build both backends from the same BRMI instance")
    rk_names = Vector{Symbol}(_rk_layout_coordinate_names(rk))
    stan = _brm_stan_coordinate_names(stan_names)
    records = _rk_transport_records(rk)
    d = brm_descriptor(sb)
    stan_pos = Dict{String,Int}(n => i for (i, n) in enumerate(stan))
    length(stan_pos) == length(stan) || error(
        "brm_coordinate_transport: Stan unconstrained names are not unique")
    totals = total_effect_blocks(d.plan)
    isempty(totals) || _brm_transport_error(:parameterization_mismatch,
        "brm_coordinate_transport: SB exact total-effect blocks for predictors " *
        "$(Tuple(b.predictor for b in totals)) absorb or mix population and " *
        "group coefficients; their coordinates are not a permutation of RK's " *
        "standardized draws. Build the SBBRMI with `total_groups=()` for this comparison.")
    pairs = BRMCoordinatePair[]
    correlations = NamedTuple[]
    simplexes = NamedTuple[]
    centered = NamedTuple[]
    for record in records
        _brm_transport_pairs!(pairs, correlations, simplexes, centered,
            Val(record.kind), record, rk, d, stan, stan_pos)
    end
    completions = _brm_transport_completions(records, pairs)
    fields = _brm_transport_car_fields(records, pairs)
    t = _brm_transport_validate(rk_names, stan, pairs, correlations, simplexes,
        centered, completions,
        isempty(completions) ? nothing : _BRMCompletionLaws(rk, completions), fields;
        prior_offset=sum(r -> get(r, :logdensity_offset, 0.0), records; init=0.0))
    _brm_transport_centered_scales(rk, t)
    t
end

# BridgeStan names a model without parameters (an unconditioned program's
# `fixed_param` model) `[""]`: no name, not one coordinate called "".
function _brm_stan_coordinate_names(names)
    stan = Vector{String}(String.(names))
    stan == [""] ? String[] : stan
end

# The centered map rebuilds each block's scales (and a Student-t block's mixing
# weights) as `exp` of their coordinates: RK's `:exp` transform, or `:floored`
# (`lo + exp(u)`) at a zero floor.
function _brm_transport_centered_scales(rk, t)
    isempty(t.centered) && return nothing
    transforms = _rk_layout_coordinate_transforms(rk)
    floors = _rk_layout_coordinate_floors(rk)
    for block in t.centered, i in vcat(block.scale_positions, block.mixing_positions)
        transforms[i] === :exp || transforms[i] === :floored && iszero(floors[i]) ||
            _brm_transport_error(:unsupported_coverage,
                "brm_coordinate_transport: centered block `$(block.binding)` scale " *
                "`$(t.rk_names[i])` has RK transform `$(repr(transforms[i]))`" *
                (transforms[i] === :floored ? " at floor $(floors[i])" : "") *
                "; the centered map rebuilds scales sampled as `exp` of their " *
                "coordinate only")
    end
    nothing
end

function _brm_transport_validate(rk_names, stan, pairs, correlations, simplexes,
        centered=NamedTuple[], completions=NamedTuple[], completion_laws=nothing,
        fields=NamedTuple[]; prior_offset=0.0)
    rk_pos = Dict{Symbol,Int}(n => i for (i, n) in enumerate(rk_names))
    length(rk_pos) == length(rk_names) || error(
        "brm_coordinate_transport: RK coordinate names are not unique")
    stan_pos = Dict{String,Int}(n => i for (i, n) in enumerate(stan))
    seen_rk = Dict{Symbol,BRMCoordinatePair}()
    seen_stan = Dict{String,BRMCoordinatePair}()
    seen_address = Dict{NamedTuple,BRMCoordinatePair}()
    for pair in pairs
        haskey(rk_pos, pair.rk) || error(
            "brm_coordinate_transport: the RK emission records coordinate " *
            "`$(pair.rk)` ($(pair.address)) that the built layout does not " *
            "carry; the emission and the build disagree")
        haskey(seen_rk, pair.rk) && error(
            "brm_coordinate_transport: RK coordinate `$(pair.rk)` is claimed by " *
            "both $(seen_rk[pair.rk].address) and $(pair.address)")
        haskey(seen_stan, pair.stan) && error(
            "brm_coordinate_transport: Stan coordinate `$(pair.stan)` is claimed " *
            "by both $(seen_stan[pair.stan].address) and $(pair.address)")
        haskey(seen_address, pair.address) && error(
            "brm_coordinate_transport: semantic address $(pair.address) is " *
            "claimed by both `$(seen_address[pair.address].rk)` and `$(pair.rk)`")
        seen_rk[pair.rk] = pair
        seen_stan[pair.stan] = pair
        seen_address[pair.address] = pair
    end
    missing_rk = [n for n in rk_names if !haskey(seen_rk, n)]
    missing_stan = [n for n in stan if !haskey(seen_stan, n)]
    if !isempty(missing_rk) || !isempty(missing_stan)
        lines = String[]
        isempty(missing_rk) || push!(lines,
            "RK coordinates with no semantic Stan counterpart: " *
            join(string.(missing_rk), ", "))
        isempty(missing_stan) || push!(lines,
            "Stan coordinates with no semantic RK counterpart: " *
            join(missing_stan, ", "))
        _brm_transport_error(:unsupported_coverage,
              "brm_coordinate_transport: the two lowerings do not pair " *
              "completely, so no transport is returned.\n  " * join(lines, "\n  ") *
              "\n  Covered: scalar parameters, scalar `x ~ Horseshoe(...)` " *
              "priors, Horseshoe coefficients (`effect(mu, x) ~ Horseshoe(...)`), " *
              "response cutpoints and " *
              "thresholds, `Ordinal` per-threshold coefficients, authored " *
              "`Dirichlet` simplexes, whole-predictor R2D2 budgets and " *
              "their residual groups, random-effect blocks scaled by " *
              "`sd(...) ~ r2d2(...)` with the coefficients that share their " *
              "budget, ordinary-prior " *
              "population and categorical coefficients (a repeated component " *
              "member's too), plain non-centered or " *
              "centered random-effect " *
              "blocks with sampled scales, stratified `gr(g, by=b)` blocks, " *
              "also declared inside a component call, " *
              "HSGP terms (grouped by `by=` too), monotonic " *
              "terms, submodel provider declarations, and missing-value " *
              "completions (RK `<column>.y_mis` with SB `<column>_y_mis`, and " *
              "non-centered RK draws `<column>.z_mis` / `.z_free` through their " *
              "law's location and scale), and `car(...)` fields, also " *
              "lowered by their unit border separator (`car_units`). Other " *
              "constructs (R2D2 priors and Horseshoe coefficients inside a " *
              "component call, smooths, GP, hyper-predicted " *
              "HSGP without `by=`, AR, measurement error, multi-membership " *
              "groups, exact-total SB emissions) " *
              "are not paired yet.")
    end
    ordered = sort(pairs; by=pair -> rk_pos[pair.rk])
    permutation = Vector{Int}(undef, length(stan))
    for pair in ordered
        permutation[stan_pos[pair.stan]] = rk_pos[pair.rk]
    end
    blocks = NamedTuple[(; block...,
            rk_positions=[rk_pos[n] for n in block.rk],
            stan_positions=[stan_pos[n] for n in block.stan])
        for block in simplexes]
    field_blocks = NamedTuple[(; block...,
            rk_positions=[rk_pos[n] for n in block.rk],
            stan_positions=[stan_pos[n] for n in block.stan])
        for block in fields]
    offset = sum((block.logdensity_offset for block in field_blocks); init=prior_offset)
    centered_blocks = NamedTuple[(; block...,
            scale_positions=[rk_pos[n] for n in block.rk_scales],
            cholesky_positions=[rk_pos[n] for n in block.rk_cholesky],
            mixing_positions=[rk_pos[n] for n in block.rk_mixing],
            rk_positions=map(n -> rk_pos[n], block.rk),
            stan_positions=map(n -> stan_pos[n], block.stan))
        for block in centered]
    completion_blocks = NamedTuple[(; block...,
            rk_positions=[rk_pos[n] for n in block.rk],
            stan_positions=[stan_pos[n] for n in block.stan])
        for block in completions]
    BRMCoordinateTransport(rk_names, stan, ordered, permutation, correlations,
        blocks, offset, centered_blocks, completion_blocks, completion_laws,
        field_blocks)
end

_brm_stan_name(stan_pos, name, address) = begin
    haskey(stan_pos, name) || error(
        "brm_coordinate_transport: Stan coordinate `$name` for $(address) is " *
        "absent from the supplied unconstrained names")
    name
end

# Scalar parameters keep their authored name on both sides.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:scalar}, record, rk, d, stan, stan_pos)
    name = String(record.declaration)
    address = (; kind=:scalar, name=record.declaration)
    haskey(stan_pos, name) || error(
        "brm_coordinate_transport: scalar parameter `$(record.declaration)` has " *
        "no Stan coordinate of the same authored name")
    push!(pairs, BRMCoordinatePair(address, record.declaration, name,
        record.declaration, (), :identity))
end

# A scalar `name ~ Horseshoe(...)`: its standardized draw and its local and
# global scales, the block's `name.raw`/`name.lambda`/`name.tau` on RK and the
# SLIC call's `name_raw`/`name_lambda`/`name_tau` on Stan.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:scalar_horseshoe}, record, rk, d, stan, stan_pos)
    for (part, local_name) in Base.pairs(record.locals)
        address = (; kind=:scalar_horseshoe, name=record.declaration, part)
        rk_name = Symbol(record.declaration, ".", local_name)
        push!(pairs, BRMCoordinatePair(address, rk_name,
            _brm_stan_name(stan_pos, string(record.declaration, "_", part), address),
            rk_name, (), :identity))
    end
end

# A level correlation's factor (`Omega ~ LKJCholesky(K, eta)`): Stan's packed
# `cholesky_factor_corr` coordinates, under the declaration's own name on both
# sides, as one whole-factor correlation entry.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:lkj_cholesky}, record, rk, d, stan, stan_pos)
    K = record.K
    for m in 1:(K * (K - 1)) ÷ 2
        address = (; kind=:level_correlation, name=record.declaration, index=m)
        push!(pairs, BRMCoordinatePair(address, Symbol(record.declaration, ".", m),
            _brm_stan_name(stan_pos, string(record.declaration, ".", m), address),
            record.declaration, (m,), :cholesky))
    end
    push!(correlations, (; group=nothing, id=nothing, target=nothing,
        declaration=record.declaration, rk_declaration=record.declaration,
        stan_carrier=String(record.declaration), K))
end

# The SB population binding of one predictor and its coefficient carrier.
function _brm_transport_population_binding(d, predictor::Symbol)
    bindings = hasproperty(d.plan, :bindings) ? d.plan.bindings : Dict()
    keys_ = [key for (key, b) in pairs(bindings)
        if b.role === :population_effect && b.logical === predictor]
    isempty(keys_) && return nothing
    length(keys_) == 1 || error(
        "brm_coordinate_transport: predictor `$predictor` owns $(length(keys_)) " *
        "SB population blocks; expected one")
    key = only(keys_)
    binding = bindings[key]
    kind = hasproperty(binding, :prior_scheme) ? binding.prior_scheme.kind : :ordinary
    labels = Symbol[c.label for c in binding.design_columns]
    # Each column is sampled on its own (`_brm_transport_horseshoe_column`).
    kind === :horseshoe && return (; key, binding, kind, output=nothing, labels)
    idxs = _brm_carrier_indices(d.outputs,
        o -> o.role === :population_effect && !isnothing(o.declaration) &&
             o.declaration.target === key && o.name !== key)
    length(idxs) == 1 || error(
        "brm_coordinate_transport: SB population block `$key` owns " *
        "$(length(idxs)) coefficient carriers; expected one")
    (; key, binding, kind, output=d.outputs[only(idxs)], labels)
end

# The Stan name of column `coefficient` in a population block with Horseshoe
# coefficients, whose columns are scalars of their own (LOCKSTEP:
# `_sb_horseshoe_popefs_model` in the StanBlocks extension).
function _brm_transport_horseshoe_column(block, coefficient)
    j = findfirst(==(coefficient), block.labels)
    shrunk = !isnothing(block.binding.prior_scheme.spec.hs[j])
    string(block.key, shrunk ? "_hs_" : "_b_", j, "_", _sb_hs_temp_infix(coefficient))
end

# A Horseshoe coefficient's standardized draw and local scale.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:horseshoe}, record, rk, d, stan, stan_pos)
    block = _brm_transport_population_binding(d, record.predictor)
    column = _brm_transport_horseshoe_column(block, record.coefficient)
    for (part, local_name) in Base.pairs(record.locals)
        address = (; kind=:horseshoe, record.predictor, record.coefficient, part)
        rk_name = Symbol(record.declaration, ".", local_name)
        push!(pairs, BRMCoordinatePair(address, rk_name,
            _brm_stan_name(stan_pos, string(column, "_", part), address),
            rk_name, (), :identity))
    end
end

# The global scale of a predictor's Horseshoe coefficients: the one they share,
# or a single coefficient's own.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:horseshoe_scale}, record, rk, d, stan, stan_pos)
    block = _brm_transport_population_binding(d, record.predictor)
    shrunk = block.labels[findall(!isnothing, block.binding.prior_scheme.spec.hs)]
    address = (; kind=:horseshoe, record.predictor, part=:tau)
    name = length(shrunk) > 1 ? string(block.key, "_", _SB_HORSESHOE_TAU) :
        string(_brm_transport_horseshoe_column(block, only(shrunk)), "_tau")
    push!(pairs, BRMCoordinatePair(address, record.declaration,
        _brm_stan_name(stan_pos, name, address), record.declaration, (), :identity))
end

function _brm_transport_population_stan(d, predictor, coefficient, stan, stan_pos)
    block = _brm_transport_population_binding(d, predictor)
    isnothing(block) && return nothing
    position = findall(==(coefficient), block.labels)
    isempty(position) && return nothing
    length(position) == 1 || error(
        "brm_coordinate_transport: coefficient `$coefficient` occurs " *
        "$(length(position)) times in SB population block `$(block.key)`")
    block.kind === :horseshoe && return _brm_stan_name(stan_pos,
        _brm_transport_horseshoe_column(block, coefficient),
        (; kind=:population, predictor, coefficient))
    block.kind in (:ordinary, :r2d2, :r2d2m2) || _brm_transport_error(:unsupported_coverage,
        "brm_coordinate_transport: SB population block `$(block.key)` uses a " *
        "`$(block.kind)` prior scheme; expected ordinary or R2D2 priors")
    coordinates = _brm_element_coordinates(block.output, stan)
    length(coordinates) == length(block.labels) || error(
        "brm_coordinate_transport: SB population carrier `$(block.output.name)` " *
        "has $(length(block.labels)) labels but $(length(coordinates)) Stan " *
        "coordinates")
    stan[coordinates[only(position)]]
end

function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:population}, record, rk, d, stan, stan_pos)
    address = (; kind=:population, predictor=record.predictor,
        coefficient=record.coefficient)
    name = _brm_transport_population_stan(d, record.predictor,
        record.coefficient, stan, stan_pos)
    if isnothing(name)
        _brm_transport_error(:unsupported_coverage,
            "brm_coordinate_transport: population coefficient $(address) has no " *
            "sampled SB coordinate. The semantic inventory does not cover this coefficient.")
    end
    index = get(record, :index, ())
    rk_name = isempty(index) ? record.declaration :
        Symbol(record.declaration, ".", join(index, "."))
    push!(pairs, BRMCoordinatePair(address, rk_name, name,
        record.declaration, index, :identity))
end

_brm_transport_level(x) = x isa CA.CategoricalValue ? CA.unwrap(x) : x

# A categorical block: in a shared SB design the columns pair by their shared
# label; a separate SB contrast block pairs by fitted level.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:population_block}, record, rk, d, stan, stan_pos)
    shared = _brm_transport_population_binding(d, record.predictor)
    if !isnothing(shared) && all(label -> label in shared.labels, record.labels)
        for (i, label) in enumerate(record.labels)
            address = (; kind=:population, predictor=record.predictor,
                coefficient=label)
            name = _brm_transport_population_stan(d, record.predictor, label,
                stan, stan_pos)
            push!(pairs, BRMCoordinatePair(address,
                Symbol(record.declaration, ".", i), name, record.declaration,
                (i,), :identity))
        end
        return
    end
    resolved = brm_population_effect_coordinates(d, record.predictor, stan;
        coefficient=record.coefficient)
    _brm_transport_categorical!(pairs, record, resolved, stan)
end

# A member's fitted levels need not be those of the first call sharing its
# program. Pair the fitted values before adding the member's leading RK index.
function _brm_transport_categorical!(pairs, record, resolved, stan;
        scope=nothing, declaration=record.declaration, prefix=())
    hasproperty(resolved, :nonreference_levels) || error(
        "brm_coordinate_transport: categorical term `$(record.coefficient)` of " *
        "predictor `$(record.predictor)` resolves to no SB categorical block")
    sb_cellmeans = resolved.coding === :cellmeans
    rk_cellmeans = record.coding === :fullrank
    sb_cellmeans == rk_cellmeans || _brm_transport_error(:parameterization_mismatch,
        "brm_coordinate_transport: categorical term `$(record.coefficient)` of " *
        "predictor `$(record.predictor)` is coded differently by the two " *
        "backends (RK $(record.coding), SB $(resolved.coding))")
    sb_levels = map(_brm_transport_level, resolved.nonreference_levels)
    length(sb_levels) == length(record.level_values) || error(
        "brm_coordinate_transport: categorical term `$(record.coefficient)` of " *
        "predictor `$(record.predictor)` has $(length(record.level_values)) RK " *
        "and $(length(sb_levels)) SB coefficients")
    positions = Dict(level => j for (j, level) in enumerate(sb_levels))
    length(positions) == length(sb_levels) || error(
        "brm_coordinate_transport: duplicate SB levels for `$(record.coefficient)`")
    for (i, raw) in enumerate(record.level_values)
        level = _brm_transport_level(raw)
        j = get(positions, level, nothing)
        isnothing(j) && error(
            "brm_coordinate_transport: categorical level $(repr(level)) of " *
            "`$(record.coefficient)` matches no SB coefficient " *
            "(SB levels $(repr(sb_levels)))")
        address = (; kind=:categorical, predictor=record.predictor,
            coefficient=record.coefficient, level)
        isnothing(scope) || (address = (; scope, address...))
        index = (prefix..., i)
        push!(pairs, BRMCoordinatePair(address,
            Symbol(declaration, ".", join(index, ".")), stan[resolved.coordinates[j]],
            declaration, index, :identity))
    end
end

# The known marginal scales of a known-value SB block, in its margin order
# (`nothing` for a sampled margin).
_brm_transport_known_scales(d, block) =
    collect(d.plan.bindings[block.binding].known_scales)

# The SB random-effect block an RK bucket (or `(; group, id)`) lowered to, and
# its ordered margins; for a marginalized `|ID|` block, its sampled active part.
# `caller` names the public entry in errors.
function _brm_sb_ranef_block(d, record; caller="brm_coordinate_transport")
    plan = d.plan
    brmi = plan.parent
    all_blocks = ranef_blocks(d)
    blocks = [b for b in all_blocks
        if b.group === record.group && b.id === record.id]
    if isnothing(record.id)
        predictors = unique(first.(record.margins))
        blocks = [b for b in blocks if begin
            binding = get(plan.bindings, b.binding, nothing)
            !isnothing(binding) && hasproperty(binding, :predictor) &&
                binding.predictor in predictors
        end]
    end
    address = (; group=record.group, id=record.id)
    length(blocks) == 1 || error(
        "$caller: random-effect block $(address) of RK " *
        "margins $(record.margins) matches $(length(blocks)) SB blocks")
    block = only(blocks)
    # A marginalized `|ID|` block samples its likelihood-active margins in a
    # carrier (src/sb_marginal_ranef.jl); RK plans that same reduced block.
    completion = get(plan.bindings, block.binding, NamedTuple())
    active = hasproperty(completion, :active) ?
        collect(plan.bindings[completion.active].margins) : nothing
    isnothing(active) ||
        (block = only(b for b in all_blocks if b.binding === completion.active))
    margins = if isnothing(record.id)
        binding = plan.bindings[block.binding]
        [_sb_ranef_design_margin(binding.predictor, c, plan.preproc) for c in binding.columns]
    else
        shared = _sb_ranefcoefnames(_sb_collect_id_buckets(brmi), record.id;
            frozen_preproc=plan.preproc, margin=_sb_ranef_design_margin)
        isnothing(active) ? shared : shared[active]
    end
    length(margins) == block.n_terms || error(
        "$caller: SB block `$(block.binding)` reports " *
        "$(length(margins)) margins for $(block.n_terms) terms")
    (; block, margins)
end

function _brm_transport_ranef_block(d, record)
    (; block, margins) = _brm_sb_ranef_block(d, record)
    block.generated && _brm_transport_error(:parameterization_mismatch,
        "brm_coordinate_transport: SB block `$(block.binding)` is drawn in " *
        "generated quantities and has no sampled coordinates")
    (; block, margins)
end

# The SB position of each RK margin of a random-effect record, among the SB
# block's ordered `margins`.
function _brm_transport_sb_margins(record, block, margins)
    K = length(record.margins)
    K == block.n_terms || _brm_transport_error(:parameterization_mismatch,
        "brm_coordinate_transport: random-effect block `$(block.binding)` has " *
        "$K RK and $(block.n_terms) SB margins")
    positions = _brm_ranef_positions(record.margin_keys, _brm_ranef_margin_key.(margins),
        "brm_coordinate_transport: random-effect block `$(block.binding)`")
    # A Cholesky factor acts on the entire ordered vector, including when
    # the factor is fixed or there is a separate one for every stratum.
    has_factor = !isnothing(record.L) || !isnothing(get(record, :known_cor, nothing))
    if has_factor && positions != 1:K
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: block `$(block.binding)` orders its margins " *
            "$(Tuple(margins)) on SB and $(record.margins) on RK; a reordered " *
            "correlation factor is not a coordinate permutation")
    end
    positions
end

# Calls `f(g, h, level)` for each level of a random-effect record's grouping,
# with `g` its row of RK's standardized draws `z` and `h` the SB level of the
# same label. Returns the RK levels and the RK row `rk_level[h]` of each SB
# level.
function _brm_transport_each_level(f, rk, record, block)
    rk_levels = _rk_ranef_record_levels(rk, record)
    G = length(rk_levels)
    G == block.n_groups || error(
        "brm_coordinate_transport: grouping `$(record.group)` has " *
        "$G RK and $(block.n_groups) SB levels")
    rk_level = Vector{Int}(undef, G)
    for (g, level) in enumerate(rk_levels)
        h = findall(l -> isequal(l, level), block.levels)
        length(h) == 1 || error(
            "brm_coordinate_transport: level $(repr(level)) of grouping " *
            "`$(record.group)` matches $(length(h)) SB levels")
        rk_level[only(h)] = g
        f(g, only(h), level)
    end
    (; rk_levels, rk_level)
end

function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Union{Val{:ranef},Val{:r2d2_ranef}}, record, rk, d, stan, stan_pos)
    (; block, margins) = _brm_transport_ranef_block(d, record)
    K = length(record.margins)
    sb_margin = _brm_transport_sb_margins(record, block, margins)
    # A centered block's effects are `diag(tau) * L * z` in SB margin order.
    block.noncentered || sb_margin == collect(1:K) || _brm_transport_error(
        :parameterization_mismatch,
        "brm_coordinate_transport: centered block `$(block.binding)` orders its " *
        "margins $(Tuple(margins)) on SB and $(record.margins) on RK; its " *
        "effects cannot be mapped margin by margin")
    base = (; group=record.group, id=record.id)
    # A derived scale is deterministic on both sides. A whole-predictor
    # budget's inputs pair at their own declarations, once even if multiple
    # groups use them; the block owns the inputs of its `sd(...) ~ r2d2(...)`.
    derived = record.kind === :r2d2_ranef
    derived == (_ranef_scale_kind(block.family) === :r2d2) ||
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: block `$(block.binding)` derives its " *
            "scales from R2D2 on only one backend")
    derived && !record.residual && _brm_transport_ranef_budgets!(pairs, simplexes,
        base, record, block, sb_margin, d, stan_pos)
    rk_scales = Symbol[]
    rk_scale_values = Tuple{Symbol,Tuple}[]
    spec = _RANEF_FAMILIES[block.family]
    tau = get(spec, :tau, nothing)
    # A known-value block (`sd(...) = value`) samples only its free scales,
    # under `<binding>_tau_free` when some scale is known; a known scale is a
    # constant on both backends and pairs with nothing.
    known_scales = get(spec, :known, false) ?
        _brm_transport_known_scales(d, block) : fill(nothing, block.n_terms)
    rk_known = get(record, :known_scales, nothing)
    free_margins = findall(isnothing, known_scales)
    for (k, margin) in enumerate(record.margins)
        derived && continue
        sb_known = !isnothing(known_scales[sb_margin[k]])
        sb_known == (!isnothing(rk_known) && !isnothing(rk_known[k])) ||
            _brm_transport_error(:parameterization_mismatch,
                "brm_coordinate_transport: margin $margin of block " *
                "`$(block.binding)` has a known scale on " *
                "$(sb_known ? "SB" : "RK") only")
        sb_known && continue
        address = (; kind=:ranef_scale, base..., margin)
        rk_name, rk_decl, rk_index = isnothing(record.scales) ?
            (Symbol(record.scale, ".", k), record.scale, (k,)) :
            (record.scales[k], record.scales[k], ())
        push!(rk_scales, rk_name)
        push!(rk_scale_values, (rk_decl, rk_index))
        if length(free_margins) < block.n_terms
            carrier = string(block.binding, "_tau_free")
            name = string(carrier, ".", only(findall(==(sb_margin[k]), free_margins)))
            single = length(free_margins) == 1 && haskey(stan_pos, carrier)
            haskey(stan_pos, name) || single || error(
                "brm_coordinate_transport: SB free scale `$carrier` of block " *
                "`$(block.binding)` has no unconstrained coordinate for margin $margin")
            push!(pairs, BRMCoordinatePair(address, rk_name,
                haskey(stan_pos, name) ? name : carrier, rk_decl, rk_index, :identity))
        elseif !isnothing(tau)
            carrier = string(block.binding, "_", tau)
            name = string(carrier, ".", sb_margin[k])
            haskey(stan_pos, name) || (K == 1 && haskey(stan_pos, carrier)) || error(
                "brm_coordinate_transport: SB scale `$carrier` of block " *
                "`$(block.binding)` has no unconstrained coordinate for margin $margin")
            push!(pairs, BRMCoordinatePair(address, rk_name,
                haskey(stan_pos, name) ? name : carrier, rk_decl, rk_index, :identity))
        else
            carrier = string(block.binding, "_log_scale")
            K == 1 && haskey(stan_pos, carrier) || error(
                "brm_coordinate_transport: SB block `$(block.binding)` " *
                "(`$(block.family)`) has no per-margin scale coordinate to pair")
            push!(pairs, BRMCoordinatePair(address, rk_name, carrier, rk_decl,
                rk_index, :exp))
        end
    end
    # Standardized draws: one per (level, margin), paired by level label. A
    # centered block pairs each with the effect of the same (level, margin).
    positions = ranef_coordinates(block, stan)
    layout = spec.layout
    G = block.n_groups
    rk_z = Matrix{Symbol}(undef, K, G)
    stan_b = Matrix{String}(undef, K, G)
    stan_values = Matrix{String}(undef, K, G)
    (; rk_levels, rk_level) = _brm_transport_each_level(rk, record, block) do g, h, level
        for (k, margin) in enumerate(record.margins)
            address = (; kind=:ranef_z, base..., level, margin)
            rk_name = Symbol(record.z, ".", g, ".", k)
            stan_name = stan[positions[sb_margin[k], h]]
            if block.noncentered
                push!(pairs, BRMCoordinatePair(address, rk_name, stan_name,
                    record.z, (g, k), :identity))
            else
                # An array-of-vectors carrier's unconstrained name at a
                # position can belong to another element (`ranef_coordinates`).
                value = _ranef_coord_name(block, layout, sb_margin[k], h)
                push!(pairs, BRMCoordinatePair(address, rk_name, stan_name,
                    record.z, (g, k), :centered, value))
                rk_z[k, h], stan_b[k, h], stan_values[k, h] = rk_name, stan_name, value
            end
        end
    end
    # A centered Student-t level's effect is `sqrt(w) * diag(tau) * L * z`, so
    # the map also reads its mixing weight, by SB level.
    rk_mixing = get(record, :mixing, nothing)
    # A known scale or correlation (`sd(...) = value`, `cor(:, ID) = R`) enters
    # the centered map as its constant; `rk_scales` names the sampled margins
    # `scale_margins` only.
    known_cor = get(spec, :known, false) ? d.plan.bindings[block.binding].known_cor : nothing
    block.noncentered || push!(centered, (; base..., margins=record.margins,
        binding=block.binding, stan_carrier=String(block.z), K, G, rk_scales,
        scale_margins=free_margins, known_scales=Tuple(known_scales),
        known_L=isnothing(known_cor) ? nothing :
            Matrix{Float64}(cholesky(Symmetric(known_cor)).L),
        rk_cholesky=isnothing(record.L) ? Symbol[] :
            [Symbol(record.L, ".", m) for m in 1:(K * (K - 1)) ÷ 2],
        rk_mixing=isnothing(rk_mixing) ? Symbol[] :
            [Symbol(rk_mixing, ".", rk_level[h]) for h in 1:G],
        rk_mixing_declaration=rk_mixing,
        rk=rk_z, stan=stan_b, stan_values, rk_declaration=record.z, rk_level,
        rk_scale_values, rk_L=record.L))
    # Student-t mixing weights: one per level, paired by level label. Both
    # backends must agree that the block is Student-t.
    stan_mixing = _ranef_mixing_coordinates(block, stan)
    isnothing(rk_mixing) == isnothing(stan_mixing) || _brm_transport_error(
        :parameterization_mismatch,
        "brm_coordinate_transport: block `$(block.binding)` is Student-t on " *
        "$(isnothing(rk_mixing) ? "SB" : "RK") only")
    if !isnothing(rk_mixing)
        for (g, level) in enumerate(rk_levels)
            h = only(findall(l -> isequal(l, level), block.levels))
            address = (; kind=:ranef_mixing, base..., level)
            push!(pairs, BRMCoordinatePair(address, Symbol(rk_mixing, ".", g),
                stan[stan_mixing[h]], rk_mixing, (g,), :identity))
        end
    end
    # Correlation factor: Stan's packed coordinates, in the same margin order.
    # A known correlation (`cor(:, ID) = R`) is data on SB and a constant on RK.
    sb_cor_known = get(spec, :known, false) &&
        !isnothing(d.plan.bindings[block.binding].known_cor)
    sb_cor_known == !isnothing(get(record, :known_cor, nothing)) || _brm_transport_error(
        :parameterization_mismatch,
        "brm_coordinate_transport: block `$(block.binding)` has a known " *
        "correlation on $(sb_cor_known ? "SB" : "RK") only")
    isnothing(record.L) && return
    carrier = _sb_ranef_correlation_carrier(block)
    for m in 1:(K * (K - 1)) ÷ 2
        address = (; kind=:ranef_correlation, base..., margins=record.margins, index=m)
        push!(pairs, BRMCoordinatePair(address, Symbol(record.L, ".", m),
            _brm_stan_name(stan_pos, string(carrier, ".", m), address),
            record.L, (m,), :cholesky))
    end
    push!(correlations, (; base..., margins=record.margins, rk_declaration=record.L,
        stan_carrier=carrier, K))
end

# The R2D2M2 budgets of a block whose scales `sd(...) ~ r2d2(...)` derives: one
# over the whole block, or one per addressed margin. Each samples its `R2`, the
# simplex that allocates it, and a reference scale for every margin declared
# without one (`include=`). A margin no statement addresses samples its own scale.
# RK's record and SB's allocation scheme both name these by margin.
function _brm_transport_ranef_budgets!(pairs, simplexes, base, record, block,
        sb_margin, d, stan_pos)
    schemes = [b.allocation_scheme for b in values(d.plan.bindings)
        if haskey(b, :allocation_scheme) && b.allocation_scheme.block[2] === record.id]
    scalar!(address, rk_name, stan_name) = push!(pairs, BRMCoordinatePair(address,
        rk_name, _brm_stan_name(stan_pos, string(stan_name), address), rk_name, (),
        :identity))
    for budget in unique(spec.r2 for spec in record.r2d2 if haskey(spec, :r2))
        members = findall(spec -> get(spec, :r2, nothing) === budget, record.r2d2)
        margins = record.margins[members]
        specs = record.r2d2[members]
        found = [s for s in schemes if Set(s.indices) == Set(sb_margin[members])]
        length(found) == 1 || _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: the R2D2 budget over margins $margins of block " *
            "`$(block.binding)` matches $(length(found)) SB budgets")
        scheme = only(found)
        entries = [findfirst(==(sb_margin[k]), scheme.indices) for k in members]
        (; phi, n) = first(specs)
        entries == [spec.entry for spec in specs] && n == scheme.n_phi ||
            _brm_transport_error(:parameterization_mismatch,
                "brm_coordinate_transport: the R2D2 budget over margins $margins of " *
                "block `$(block.binding)` allocates its shares differently: RK " *
                "$n shares, margins at $(Tuple(spec.entry for spec in specs)); SB " *
                "$(scheme.n_phi) shares, margins at $(Tuple(entries))")
        scalar!((; kind=:ranef_r2, base..., margins), budget, scheme.r2_name)
        address = (; kind=:ranef_shares, base..., margins)
        # A single share is the constant 1 and has no coordinate.
        n > 1 && _brm_transport_simplex!(pairs, simplexes, address,
            [Symbol(phi, ".", j) for j in 1:(n - 1)], phi, scheme.phi_name,
            [_brm_stan_name(stan_pos, string(scheme.phi_name, ".", j), address)
                for j in 1:(n - 1)])
        for (margin, spec, entry) in zip(margins, specs, entries)
            spec.sampled_reference && scalar!((; kind=:ranef_reference, base..., margin),
                spec.reference, scheme.references[entry])
        end
    end
    for (k, spec) in enumerate(record.r2d2)
        haskey(spec, :free) && scalar!((; kind=:ranef_scale, base...,
            margin=record.margins[k]), spec.free,
            _sb_r2d2_free_scale(block.binding, sb_margin[k]))
    end
end

# The Stan carrier of a random-effect block's correlation Cholesky factor.
_sb_ranef_correlation_carrier(block) = string(block.binding, "_L")

# The unconstrained Stan names of one SB carrier, in element order.
function _brm_transport_elements(output, stan, address)
    positions = _brm_element_coordinates(output, stan)
    isempty(positions) && error(
        "brm_coordinate_transport: SB carrier `$(output.name)` for $(address) has " *
        "no coordinate among the supplied unconstrained names")
    stan[positions]
end

_brm_transport_is_simplex(output) = string(output.type) == "simplex"

# One simplex block: the K-1 free RK coordinates `rk_names` of
# `rk_declaration` with the K-1 free coordinates of SB carrier `output`. A
# `column` names one simplex column of a two-axis RK declaration.
function _brm_transport_simplex!(pairs, simplexes, address, rk_names,
        rk_declaration, output, stan; column=nothing)
    _brm_transport_is_simplex(output) || error(
        "brm_coordinate_transport: RK simplex $(address) pairs with SB carrier " *
        "`$(output.name)` of type `$(output.type)`, not a simplex")
    names = _brm_transport_elements(output, stan, address)
    K = length(rk_names) + 1
    length(names) == K - 1 || error(
        "brm_coordinate_transport: simplex $(address) has $(K - 1) free RK and " *
        "$(length(names)) free Stan coordinates")
    count = _brm_output_coordinate_count(output)
    isnothing(count) || count == K || error(
        "brm_coordinate_transport: SB simplex `$(output.name)` has $count " *
        "elements; RK's has $K")
    _brm_transport_simplex!(pairs, simplexes, address, rk_names, rk_declaration,
        output.name, names; column)
end

# The same block from the K-1 free Stan coordinates `names` of `carrier`.
function _brm_transport_simplex!(pairs, simplexes, address, rk_names,
        rk_declaration, carrier::Symbol, names::Vector{String}; column=nothing)
    for (j, (rk_name, stan_name)) in enumerate(zip(rk_names, names))
        push!(pairs, BRMCoordinatePair((; address..., index=j), rk_name, stan_name,
            rk_declaration, column === nothing ? (j,) : (j, column), :simplex))
    end
    push!(simplexes, (; address, rk_declaration, column,
        stan_carrier=String(carrier), K=length(rk_names) + 1,
        rk=collect(Symbol, rk_names), stan=names))
end

# A monotonic component: its increments are a simplex block resolved through
# the formula term's `:simplex` role, and its coefficient is the population
# column that SB labels with the same term's public label (`mo_<c>`, whichever
# carrier the occurrence emitted). In a joint block (`column`), the predictor
# owns one simplex column and one coefficient entry.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:monotonic}, record, rk, d, stan, stan_pos)
    head = record.head === :mo ? mo : mo1
    entry = _brm_term_entry(d, record.predictor,
        e -> getf(e.value) === head &&
            name(_sb_named_inner(record.head, only(getargs(e.value)))) === record.source,
        "`$(record.head)($(record.source))`")
    output = _brm_term_parameter_output(d, record.predictor, entry, :simplex)
    address = (; kind=:simplex, predictor=record.predictor, term=entry.term)
    increments = Symbol(record.declaration, ".simplex_incr")
    free = length(_brm_transport_elements(output, stan, address))
    column = get(record, :column, nothing)
    rk_names = column === nothing ? [Symbol(increments, ".", j) for j in 1:free] :
        [Symbol(increments, ".", j, ".", column) for j in 1:free]
    _brm_transport_simplex!(pairs, simplexes, address, rk_names, increments, output,
        stan; column)
    record.beta || return
    coefficient = (; kind=:population, predictor=record.predictor,
        coefficient=entry.term)
    stan_name = _brm_transport_population_stan(d, record.predictor,
        entry.term, stan, stan_pos)
    isnothing(stan_name) && _brm_transport_error(:unsupported_coverage,
        "brm_coordinate_transport: monotonic coefficient $(coefficient) has no " *
        "sampled SB population coordinate")
    beta = something(get(record, :beta_declaration, nothing), Symbol(record.declaration, ".beta"))
    index = get(record, :beta_index, ())
    rk_name = isempty(index) ? beta : Symbol(beta, ".", join(index, "."))
    push!(pairs, BRMCoordinatePair(coefficient, rk_name, stan_name, beta, index, :identity))
end

# An areal field, paired by its area column and parameter roles: scale and
# mixing share as scalars, the structured and unstructured fields elementwise
# (both backends order them by the same fitted graph). A field lowered by its
# unit border separator (`car_units`) pairs its RK draws, the shared ones and
# then each unit's, with Stan's field entries as block positions
# (`:car_separated`); the field moves through the separation's map
# (`_brm_transport_car_fields`).
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:car}, record, rk, d, stan, stan_pos)
    entry = _brm_term_entry(d, record.predictor,
        e -> getf(e.value) === car &&
            name(_sb_named_inner(:car, first(getargs(e.value)))) === record.area,
        "`car($(record.area))`")
    separation = get(record, :separation, nothing)
    base = (; kind=:car, predictor=record.predictor, term=entry.term)
    roles = record.type === :bym2 ?
        ((:sd, :sigma, false), (:mixing, :rho, false),
         (:structured, :phi, true), (:unstructured, :theta, true)) :
        # a scaled ICAR field's `theta` holds its islands' own effects
        _brm_car_scaled_icar(record) ?
        ((:sd, :sigma, false), (:structured, :phi, true), (:unstructured, :theta, true)) :
        ((:sd, :sigma, false), (:structured, :phi, true))
    for (parameter, local_name, elementwise) in roles
        # A role held at a known value, or set to a value computed from model
        # values, is no coordinate on either backend.
        isnothing(_brm_term_assigned_value(d.plan.parent, record.predictor,
            entry.value, parameter)) || continue
        # a scaled ICAR field over a graph without islands has no `theta`
        parameter === :unstructured && _brm_car_scaled_icar(record) &&
            record.n_island == 0 && continue
        stan_names = _brm_transport_elements(
            _brm_term_parameter_output(d, record.predictor, entry, parameter), stan,
            (; base..., parameter))
        declaration = Symbol(record.declaration, ".", getproperty(record.locals, local_name))
        if parameter === :structured && separation !== nothing
            draws = _brm_transport_car_draws(record)
            length(draws) == length(stan_names) || error(
                "brm_coordinate_transport: internal: separated `car($(record.area))` " *
                "has $(length(draws)) RK draws for $(length(stan_names)) Stan areas")
            for (j, ((rk_declaration, k), stan_name)) in enumerate(zip(draws, stan_names))
                push!(pairs, BRMCoordinatePair((; base..., parameter, index=j),
                    Symbol(rk_declaration, ".", k), stan_name, rk_declaration, (k,),
                    :car_separated))
            end
        elseif elementwise
            for (j, stan_name) in enumerate(stan_names)
                push!(pairs, BRMCoordinatePair((; base..., parameter, index=j),
                    Symbol(declaration, ".", j), stan_name, declaration, (j,), :identity))
            end
        else
            push!(pairs, BRMCoordinatePair((; base..., parameter, index=1),
                declaration, only(stan_names), declaration, (), :identity))
        end
    end
end

# A separated field's RK draws in block order, each `(declaration, element)`:
# the shared draws `w`, then each unit's draws `z_u` in draw order.
function _brm_transport_car_draws(record)
    separation = record.separation
    draws = Tuple{Symbol,Int}[]
    if record.locals.w !== nothing
        w = Symbol(record.declaration, ".", record.locals.w)
        append!(draws, ((w, k) for k in 1:separation.m))
    end
    for (b, z) in zip(separation.blocks, record.locals.z)
        z === nothing && continue
        declaration = Symbol(record.declaration, ".", z)
        append!(draws, ((declaration, j) for j in 1:b.ndraws))
    end
    draws
end

# Each separated field's map: its separation, its units' draws and the
# constant log-density offset (`BRMCoordinateTransport`), with the RK draws
# and Stan areas of its `:car_separated` pairs in block order.
function _brm_transport_car_fields(records, pairs)
    fields = NamedTuple[]
    for record in records
        record.kind === :car && get(record, :separation, nothing) !== nothing || continue
        paired = [pair for pair in pairs if pair.relation === :car_separated &&
            pair.address.predictor === record.predictor &&
            startswith(String(pair.rk), string(record.declaration, "."))]
        sort!(paired; by=pair -> pair.address.index)
        sep = record.separation.fit.separation
        # RK's standard normals (each unit draw, each component's total) against
        # Stan's unnormalized ICAR plus a normalized per-component sum.
        n = sep.ndraws + length(sep.blocks)
        offset = -n / 2 * log(2pi) +
            sum((log(0.001 * size) + log(2pi) / 2 for size in sep.comp_size); init=0.0)
        push!(fields, (; address=first(paired).address[(:kind, :predictor, :term)],
            area=record.area, rk_declaration=record.declaration,
            value=Symbol(record.declaration, ".", record.locals.phi),
            separation=sep, shared=_brm_car_shared_data(sep.blocks, sep.m),
            m=record.separation.m,
            units=[(; unit=b.unit, draw_range=b.draw_range) for b in record.separation.blocks],
            rk=[pair.rk for pair in paired], stan=[pair.stan for pair in paired],
            logdensity_offset=offset))
    end
    fields
end

# A separated field in graph order from its shared coordinates `w` and unit
# draws `z` (`_brm_car_field`).
function _brm_car_field_values(block, w::AbstractVector, z::AbstractVector)
    d = block.shared
    _brm_car_field(_brm_car_shared_values(w, d.last, d.scale, d.weight), z,
        block.separation)
end

# Its inverse: the coordinates `(w, z)` of a field `phi` (graph order).
function _brm_car_field_draws(block, phi::AbstractVector)
    d = block.shared
    x, z = _brm_car_field_coordinates(phi, block.separation)
    _brm_car_shared_draws(x, d.last, d.scale, d.weight), z
end

# Its transpose: the cotangents of `(w, z)` from those of `phi`.
function _brm_car_field_pullback(block, g::AbstractVector)
    d = block.shared
    gx, gz = _brm_car_field_transpose(g, block.separation)
    vcat(_brm_car_shared_pullback(gx, d.last, d.scale, d.weight), gz)
end

_brm_car_field_split(block, u) =
    (u[block.rk_positions[1:block.m]], u[block.rk_positions[(block.m + 1):end]])

# A grouped stationary AR(1) walk, paired by its step axis and parameter roles:
# marginal SD and persistence as scalars, and the innovations by (group, step).
# SB draws them as the flat column-major `eta` (entry `(w - 1) * P + g`), RK as
# the matrix `eta[g, w]`; both order groups and steps by the fitted grid.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:cdar}, record, rk, d, stan, stan_pos)
    entry = _brm_term_entry(d, record.predictor,
        e -> getf(e.value) === cdar &&
            name(_sb_named_inner(:cdar, only(getargs(e.value)))) === record.step,
        "`cdar($(record.step))`")
    base = (; kind=:cdar, predictor=record.predictor, term=entry.term)
    P = length(record.levels)
    for (parameter, local_name) in ((:sd, :sigma), (:ar, :rho), (:innovations, :eta))
        # A role held at a known value, or set to a value computed from model
        # values, is no coordinate on either backend.
        isnothing(_brm_term_assigned_value(d.plan.parent, record.predictor,
            entry.value, parameter)) || continue
        stan_names = _brm_transport_elements(
            _brm_term_parameter_output(d, record.predictor, entry, parameter), stan,
            (; base..., parameter))
        declaration = Symbol(record.declaration, ".", getproperty(record.locals, local_name))
        if parameter === :innovations
            length(stan_names) == P * length(record.steps) || error(
                "brm_coordinate_transport: cdar $(base) has $(P * length(record.steps)) RK " *
                "and $(length(stan_names)) SB innovations")
            for (j, stan_name) in enumerate(stan_names)
                w, g = divrem(j - 1, P) .+ 1
                push!(pairs, BRMCoordinatePair((; base..., parameter, index=j),
                    Symbol(declaration, ".", g, ".", w), stan_name, declaration, (g, w),
                    :identity))
            end
        else
            push!(pairs, BRMCoordinatePair((; base..., parameter, index=1),
                declaration, only(stan_names), declaration, (), :identity))
        end
    end
end

# A single-path random walk, paired by its time axis and parameter roles: the
# innovation scale as a scalar, and elementwise in step order the innovations
# (zero start) or the standardized values (sum to zero), which both backends
# sample in the same coordinates.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:rw}, record, rk, d, stan, stan_pos)
    entry = _brm_term_entry(d, record.predictor,
        e -> getf(e.value) === rw &&
            name(_sb_named_inner(:rw, only(getargs(e.value)))) === record.time,
        "`rw($(record.time))`")
    base = (; kind=:rw, predictor=record.predictor, term=entry.term)
    for (parameter, local_name) in Base.pairs(_brm_term_parameter_bindings(rw, entry.value))
        # A scale held at a known value, or set to a value computed from model
        # values, is no coordinate on either backend.
        isnothing(_brm_term_assigned_value(d.plan.parent, record.predictor,
            entry.value, parameter)) || continue
        stan_names = _brm_transport_elements(
            _brm_term_parameter_output(d, record.predictor, entry, parameter), stan,
            (; base..., parameter))
        declaration = Symbol(record.declaration, ".", getproperty(record.locals, local_name))
        if parameter === :sd
            push!(pairs, BRMCoordinatePair((; base..., parameter, index=1),
                declaration, only(stan_names), declaration, (), :identity))
        else
            for (j, stan_name) in enumerate(stan_names)
                push!(pairs, BRMCoordinatePair((; base..., parameter, index=j),
                    Symbol(declaration, ".", j), stan_name, declaration, (j,), :identity))
            end
        end
    end
end

# A GMRF term's SB entry, the fitted state it was prepared with, and the
# identity its pairs carry.
function _brm_transport_gmrf_term(record, d, kind::Symbol)
    entry = _brm_term_entry(d, record.predictor,
        e -> getf(e.value) === gmrf && _brm_transport_gmrf_axes(e.value) == record.axes,
        "`gmrf$(record.axes)`")
    target = _brm_lp_emitted_name(record.predictor, entry.link)
    prepared = only(e.const_.prepared for e in values(d.plan.preproc)
        if e.kind === :gmrf && e.const_.prepared.state.target === target &&
            e.const_.prepared.source == record.axes)
    (; entry, base=(; kind, predictor=record.predictor, term=entry.term), state=prepared.state)
end

# Pair a GMRF term's sampled scales and its `n` field coordinates.
# `field_state(j)` gives RK field coordinate `j`'s identity and the position of
# the same state in the SB field.
function _brm_transport_gmrf_pairs!(field_state, pairs, record, d, stan, entry, base, n)
    for (parameter, local_name) in ((:sd, :sigma), (:spatial_length, :spatial_length),
            (:temporal_length, :temporal_length), (:field, :field))
        # A spatial field's temporal length is a constant of both programs.
        parameter === :temporal_length && _brm_gmrf_spatial_term(entry.value) && continue
        isnothing(_brm_term_assigned_value(d.plan.parent, record.predictor,
            entry.value, parameter)) || continue
        names = _brm_transport_elements(
            _brm_term_parameter_output(d, record.predictor, entry, parameter), stan,
            (; base..., parameter))
        declaration = Symbol(record.declaration, ".", getproperty(record.locals, local_name))
        if parameter === :field
            length(names) == n || _brm_transport_error(:parameterization_mismatch,
                "brm_coordinate_transport: GMRF $(base) field coordinate count disagrees")
            for j in 1:n
                coordinate, k = field_state(j)
                push!(pairs, BRMCoordinatePair((; base..., parameter, coordinate...),
                    Symbol(declaration, ".", j), names[k], declaration, (j,), :identity))
            end
        else
            push!(pairs, BRMCoordinatePair((; base..., parameter, index=1),
                declaration, only(names), declaration, (), :identity))
        end
    end
    nothing
end

# A native field's scalar roles and joint state. State positions are paired
# by fitted vertex/channel/time identities, never by the observation order.
function _brm_transport_gmrf_axes(term)
    args = _brm_gmrf_arguments(term)
    (name.(args.axes)..., (args.time === nothing ? () : (name(args.time),))...,
        (args.channel === nothing ? () : (name(args.channel),))...)
end
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:gmrf}, record, rk, d, stan, stan_pos)
    (; entry, base, state) = _brm_transport_gmrf_term(record, d, :gmrf)
    for key in (:vertices, :cells)
        isequal(only(rk.plan.columns[getproperty(record.mesh_inputs, key)]),
            getproperty(state, key)) || _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: GMRF $(base) has different fitted mesh $key")
    end
    layout = _BRMGMRFStateLayout(record.state_axes.nvertices,
        record.state_axes.channels, record.state_axes.times)
    layout.nvertices == state.layout.nvertices &&
        Set(layout.channels) == Set(state.channels) && Set(layout.times) == Set(state.times) ||
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: GMRF $(base) has different fitted state axes")
    time_index = Dict(t => i for (i, t) in enumerate(state.times))
    channel_index = Dict(c => i for (i, c) in enumerate(state.channels))
    _brm_transport_gmrf_pairs!(pairs, record, d, stan, entry, base, layout.ncoordinates) do j
        coordinate = _brm_gmrf_state_coordinate(layout, j)
        coordinate, coordinate.vertex + layout.nvertices *
            ((channel_index[coordinate.channel] - 1) + length(state.channels) *
                (time_index[coordinate.time] - 1))
    end
end

# A footprint field's states follow from its rows and neighbour count alone, so
# both backends hold them in one order; the channel axis is paired by label.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:gmrf_footprint}, record, rk, d, stan, stan_pos)
    (; entry, base, state) = _brm_transport_gmrf_term(record, d, :gmrf_footprint)
    footprint = state.footprint
    record.neighbors == state.neighbors && record.state_axes.times == state.times &&
        Set(record.state_axes.channels) == Set(state.channels) ||
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: GMRF $(base) has a different fitted footprint")
    C = length(state.channels)
    channel_index = Dict(c => i for (i, c) in enumerate(state.channels))
    _brm_transport_gmrf_pairs!(pairs, record, d, stan, entry, base, footprint.ncoordinates) do j
        state_position = (j - 1) ÷ C
        label = record.state_axes.channels[j - C * state_position]
        _brm_vecchia_coordinate(footprint, record.state_axes.channels, j),
            channel_index[label] + C * state_position
    end
end

# Independent cell fields (`field ~ 0 + gmrf(...)` in a `@plate` cell): RK
# declares one field per current cell, SB's cell formula fit one per fitted
# label. Cells pair by label, scalar roles per cell, and state positions by
# (label, vertex, channel, time), never by cell or observation order. RK's
# per-cell supports are fitted from its bound fit-role inputs, as its graph
# fits them.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:cell_gmrf}, record, rk, d, stan, stan_pos)
    base = (; kind=:cell_gmrf, kernel=record.kernel, name=record.name)
    fits = [e.const_ for e in values(d.plan.preproc) if e.kind === :cell_formulas &&
        e.const_.context == (record.kernel,) &&
        any(p -> p.logical === record.name, e.const_.predictors)]
    length(fits) == 1 || _brm_transport_error(:parameterization_mismatch,
        "brm_coordinate_transport: cell field $(base) has no unique SB cell formula fit")
    fit = only(fits)
    emitted = only(p.emitted for p in fit.predictors if p.logical === record.name)
    states = map(fit.cells) do cell
        only(e.const_.prepared.state for e in values(cell.preproc)
            if e.kind === :gmrf && e.const_.prepared.state.target === emitted)
    end
    columns = rk.plan.columns
    f = record.fit
    fitted = brm_gmrf_cell_supports(only(columns[f.vertices]), only(columns[f.cells]),
        columns[f.time], f.channel === nothing ? nothing : columns[f.channel],
        columns[f.group], record.nchannels)
    labels = columns[record.labels]
    supports = brm_gmrf_cell_select(fitted, labels)
    stan_cell = Dict(label => i for (i, label) in enumerate(fit.labels))
    length(labels) == length(fit.labels) && all(l -> haskey(stan_cell, l), labels) ||
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: cell field $(base) has different cells on RK and SB")
    outputs(role) = [o for o in d.outputs if o.kind === :parameter &&
        o.declaration !== nothing && o.declaration.context == fit.context &&
        o.component === role && record.name in o.predictors]
    rk_names = Set(_rk_layout_coordinate_names(rk))
    for (role, local_name) in ((:sd, :sigma), (:spatial_length, :spatial_length),
            (:temporal_length, :temporal_length))
        declaration = Symbol(record.declaration, ".", getproperty(record.locals, local_name))
        first_name = Symbol(declaration, ".", 1)
        known = !(first_name in rk_names)
        found = outputs(role)
        known && isempty(found) && continue
        length(found) == 1 && !known || _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: cell field $(base) `$role` is sampled on one backend only")
        names = stan[_brm_element_coordinates(only(found), stan)]
        length(names) == length(labels) || error(
            "brm_coordinate_transport: cell field $(base) `$role` has $(length(names)) SB entries")
        for (j, label) in enumerate(labels)
            push!(pairs, BRMCoordinatePair((; base..., parameter=role, cell=label),
                Symbol(declaration, ".", j), names[stan_cell[label]], declaration, (j,),
                :identity))
        end
    end
    field = only(outputs(:field))
    names = stan[_brm_element_coordinates(field, stan)]
    offsets = cumsum([0; [s.layout.ncoordinates for s in states]])
    length(names) == last(offsets) || error(
        "brm_coordinate_transport: cell field $(base) has $(length(names)) SB field " *
        "entries; its fitted cells hold $(last(offsets))")
    declaration = Symbol(record.declaration, ".", record.locals.field)
    for (j, label) in enumerate(labels)
        s = stan_cell[label]
        state, layout = states[s], supports[j].layout
        layout.nvertices == state.layout.nvertices &&
            Set(layout.channels) == Set(state.channels) && Set(layout.times) == Set(state.times) ||
            _brm_transport_error(:parameterization_mismatch,
                "brm_coordinate_transport: cell field $(base) cell `$label` has different fitted state axes")
        time_index = Dict(t => i for (i, t) in enumerate(state.times))
        channel_index = Dict(c => i for (i, c) in enumerate(state.channels))
        for k in 1:layout.ncoordinates
            coordinate = _brm_gmrf_state_coordinate(layout, k)
            m = coordinate.vertex + layout.nvertices *
                ((channel_index[coordinate.channel] - 1) + length(state.channels) *
                    (time_index[coordinate.time] - 1))
            push!(pairs, BRMCoordinatePair((; base..., parameter=:field, cell=label, coordinate...),
                Symbol(declaration, ".", j, ".", k), names[offsets[s] + m], declaration,
                (j, k), :identity))
        end
    end
    nothing
end

# An HSGP component, paired by its formula axes and parameter roles. A grouped
# one (`by = g`) pairs below.
_brm_transport_hsgp_axes(t) = Tuple(name(_sb_named_inner(:hsgp, a)) for a in getargs(t))
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:hsgp}, record, rk, d, stan, stan_pos)
    record.grouped && return _brm_transport_grouped_hsgp!(pairs, record, rk, d, stan,
        stan_pos)
    entry = _brm_term_entry(d, record.predictor,
        e -> getf(e.value) === hsgp && !haskey(getkwargs(e.value), :by) &&
            _brm_transport_hsgp_axes(e.value) == record.axes,
        "ungrouped `hsgp$(record.axes)`")
    base = (; kind=:hsgp, predictor=record.predictor, term=entry.term)
    role_names(parameter) = _brm_transport_elements(
        _brm_term_parameter_output(d, record.predictor, entry, parameter), stan,
        (; base..., parameter))
    scale = record.declaration
    # A length scale or amplitude held at a known value, or set to a value
    # computed from model values, has no coordinate to pair on either backend.
    known(parameter) = !isnothing(_brm_term_assigned_value(d.plan.parent,
        record.predictor, entry.value, parameter))
    if !known(:length_scale)
        rho = role_names(:length_scale)
        rk_rho = record.iso ? [Symbol(scale, ".rho_iso")] :
            [Symbol(scale, ".rho_", j) for j in eachindex(record.axes)]
        length(rk_rho) == length(rho) || error(
            "brm_coordinate_transport: HSGP $(base) has $(length(rk_rho)) RK and " *
            "$(length(rho)) SB length scales")
        for (j, (rk_name, stan_name)) in enumerate(zip(rk_rho, rho))
            push!(pairs, BRMCoordinatePair((; base..., parameter=:length_scale, index=j),
                rk_name, stan_name, rk_name, (), :identity))
        end
    end
    sigma = Symbol(scale, ".sigma")
    known(:sd) || push!(pairs, BRMCoordinatePair((; base..., parameter=:sd, index=1),
        sigma, only(role_names(:sd)), sigma, (), :identity))
    weights = Symbol(scale, ".beta_raw")
    for (j, stan_name) in enumerate(role_names(:basis_weights))
        push!(pairs, BRMCoordinatePair((; base..., parameter=:basis_weights, index=j),
            Symbol(weights, ".", j), stan_name, weights, (j,), :identity))
    end
end

# A grouped HSGP `hsgp(x...; by = g)`, paired by its term, parameter roles and
# level labels: the length scale and amplitude, or, for a hyper-predicted one,
# its intercept, level-effect scale and level effects; a multigroup coordinate
# field's own spatial scale; and the standardized weights by (level, basis
# function). SB draws the weights as the flat `zflat_<suffix>`, level-major
# (`_grouped_hsgp_blocks`). The weights of `cor = multigroup((x, y), …)` sit
# on an inducing grid or at inducing positions shared by every level, which
# both backends build from the same level coordinates, so they pair by (grid
# point, basis function). A hyper-predicted term without `by` has no SB block;
# validation names its coordinates.
function _brm_transport_grouped_hsgp!(pairs, record, rk, d, stan, stan_pos)
    isnothing(record.group) && return nothing
    entry = _brm_term_entry(d, record.predictor,
        e -> getf(e.value) === hsgp && haskey(getkwargs(e.value), :by) &&
            _brm_structured_group_name((; kwarg=:by), e.value) === record.group &&
            _brm_transport_hsgp_axes(e.value) == record.axes,
        "`hsgp$(record.axes)` grouped by `$(record.group)`")
    base = (; kind=:hsgp, predictor=record.predictor, term=entry.term)
    owner = _brm_stan_name(_brm_term_owner_output(d, record.predictor, entry).declaration)
    blocks = [b for b in _grouped_hsgp_blocks(d.plan, d.stan) if b.term === owner]
    length(blocks) == 1 || error(
        "brm_coordinate_transport: grouped HSGP $(base) reads $(length(blocks)) SB " *
        "weight blocks; expected one")
    block = only(blocks)
    locals = record.locals
    declaration = record.declaration
    # SB's level position of each RK level, by label.
    sb_level = map(record.levels) do level
        h = findall(l -> isequal(_brm_transport_level(l), _brm_transport_level(level)),
            block.levels)
        length(h) == 1 || error(
            "brm_coordinate_transport: level $(repr(level)) of grouped HSGP $(base) " *
            "matches $(length(h)) SB levels")
        only(h)
    end
    role_names(parameter) = _brm_transport_elements(
        _brm_term_parameter_output(d, record.predictor, entry, parameter), stan,
        (; base..., parameter))
    function pair_local!(parameter, rk_local)
        rk_names = _brm_transport_local_elements(rk, declaration, rk_local)
        stan_names = role_names(parameter)
        length(rk_names) == length(stan_names) || error(
            "brm_coordinate_transport: grouped HSGP $(base) `$parameter` has " *
            "$(length(rk_names)) RK and $(length(stan_names)) SB coordinates")
        for (j, (rk_name, stan_name)) in enumerate(zip(rk_names, stan_names))
            local_declaration, index = _brm_transport_scoped(rk_name)
            push!(pairs, BRMCoordinatePair((; base..., parameter, index=j), rk_name,
                stan_name, local_declaration, index, :identity))
        end
    end
    plans = _brm_term_hyper_plans(d.plan, record.predictor, entry.value)
    for parameter in (:length_scale, :sd)
        sampled = getproperty(locals.scales, parameter)
        if !any(p -> p.hyper === parameter, plans)
            # A known length scale or amplitude is a constant on both backends.
            isnothing(sampled) || pair_local!(parameter, sampled)
            continue
        end
        isnothing(sampled) || pair_local!(Symbol(parameter, :_intercept), sampled)
        for column in _sb_hyper_plan_for(plans, parameter).slopes
            role = _brm_hyper_slope_role(parameter, column)
            pair_local!(role, locals.slopes[role])
        end
        effects = getproperty(locals.hypers, parameter)
        isnothing(effects) && continue
        pair_local!(Symbol(parameter, :_ranef_sd), effects.scale)
        # Level effects: one per level, by label.
        stan_z = role_names(Symbol(parameter, :_ranef_z))
        length(stan_z) == length(record.levels) || error(
            "brm_coordinate_transport: grouped HSGP $(base) has " *
            "$(length(record.levels)) RK levels and $(length(stan_z)) SB " *
            "`$(parameter)` level effects")
        z = Symbol(declaration, ".", effects.z)
        for (g, level) in enumerate(record.levels)
            push!(pairs, BRMCoordinatePair(
                (; base..., parameter=Symbol(parameter, :_ranef_z),
                   level=_brm_transport_level(level)),
                Symbol(z, ".", g), stan_z[sb_level[g]], z, (g,), :identity))
        end
    end
    lambda = get(locals, :lambda, nothing)
    if !isnothing(lambda)
        address = (; base..., parameter=:spatial_scale, index=1)
        rk_name = only(_brm_transport_local_elements(rk, declaration, lambda))
        push!(pairs, BRMCoordinatePair(address, rk_name,
            _brm_stan_name(stan_pos, String(_brm_multigroup_own_lambda(owner)), address),
            rk_name, (), :identity))
    end
    block.generated && return nothing
    # Weights: an `n_rows × n_basis` matrix of Stan positions, one row per level
    # (by label) or per inducing point (in order).
    positions = _grouped_hsgp_weight_coordinates(block, stan)
    weights = Symbol(declaration, ".", locals.weights)
    rk_weights = _brm_transport_local_elements(rk, declaration, locals.weights)
    length(rk_weights) == length(positions) || error(
        "brm_coordinate_transport: grouped HSGP $(base) has $(length(rk_weights)) " *
        "RK and $(length(positions)) SB weights")
    for rk_name in rk_weights
        r, j = last(_brm_transport_scoped(rk_name))
        row = block.per_level ? sb_level[r] : r
        row <= size(positions, 1) && j <= size(positions, 2) || error(
            "brm_coordinate_transport: grouped HSGP $(base) weight `$rk_name` lies " *
            "outside SB's $(size(positions, 1)) × $(size(positions, 2)) weights")
        address = block.per_level ?
            (; base..., parameter=:basis_weights,
               level=_brm_transport_level(record.levels[r]), index=j) :
            (; base..., parameter=:basis_weights, point=r, index=j)
        push!(pairs, BRMCoordinatePair(address, rk_name, stan[positions[row, j]],
            weights, (r, j), :identity))
    end
    nothing
end

# The RK coordinates of a block local, `<declaration>.<local>[.<index>...]`, in
# column-major element order.
_brm_transport_local_elements(rk, declaration::Symbol, locals::Tuple) =
    reduce(vcat, (_brm_transport_local_elements(rk, declaration, local_name)
                  for local_name in locals); init=Symbol[])

function _brm_transport_local_elements(rk, declaration::Symbol, rk_local::Symbol)
    stem = Symbol(declaration, ".", rk_local)
    found = Tuple{Tuple,Symbol}[]
    for rk_name in _rk_layout_coordinate_names(rk)
        scoped = _brm_transport_scoped(rk_name)
        !isnothing(scoped) && first(scoped) === stem || continue
        push!(found, (last(scoped), rk_name))
    end
    sort!(found; by=x -> reverse(first(x)))
    Symbol[last(x) for x in found]
end

# The RK coordinate `<target>.<path>[.<index>...]` split into its declaration
# path and integer element index; `nothing` when a segment after the first
# integer is not one.
function _brm_transport_scoped(name::Symbol)
    parts = split(String(name), '.')
    k = findfirst(p -> !isnothing(tryparse(Int, p)), parts)
    isnothing(k) && return (Symbol(name), ())
    index = map(p -> tryparse(Int, p), parts[k:end])
    any(isnothing, index) && return nothing
    (Symbol(join(parts[1:(k - 1)], ".")), Tuple(index))
end

# RK puts the member first. Stan puts it last in a rectangular carrier of scalars
# or vectors, and packs member vectors end-to-end in a segmented vector.
function _brm_transport_member_index(output, index)
    isempty(index) && return index
    if length(index) == 2 && length(output.size) == 1 && !isnothing(output.segments)
        member, position = index
        member in eachindex(output.segments) || return nothing
        segment = _brm_member_segment(output.segments, member)
        position in eachindex(segment) || return nothing
        return (segment[position],)
    end
    (Base.tail(index)..., first(index))
end

# A matrix declared in every cell is one Stan array of them,
# `array[C] matrix[m, n]`, where the cell stays first, as on RK.
_brm_transport_is_matrix_array(output) =
    output.type === :matrix && length(output.size) == 3

# Pair such an array's elements. Stan stores one whole matrix after another
# while `param_unc_names` lists the block first-index-fastest, so the name at an
# element's position can belong to another element, as in `ranef_coordinates`.
function _brm_transport_matrix_array_pairs!(pairs, address, elements, declaration,
        relation, output, positions, stan)
    ordered = sort(elements; by=e -> (first(e.index), reverse(Base.tail(e.index))))
    values = [string(output.name, ".", join(e.index, ".")) for e in ordered]
    names = stan[sort!(collect(positions))]
    issetequal(values, names) && length(values) == length(names) || _brm_transport_error(
        :parameterization_mismatch,
        "brm_coordinate_transport: RK declaration `$declaration` and the SB matrix array " *
        "`$(output.name)` have different elements")
    for (element, name, value) in zip(ordered, names, values)
        push!(pairs, BRMCoordinatePair((; address..., index=element.index),
            element.name, name, declaration, element.index, relation, value))
    end
    nothing
end

# A provider's or missing completion's scoped declarations. RK scopes each
# under its target (`loc.inner.slope`, `age.y_mis`); StanBlocks inlines the
# submodel under `_`-joined names owned by that target declaration. Only
# sampled outputs that declaration owns are candidates; the validator names
# any RK declaration without a matching sampled SB output.
function _brm_transport_scoped_pairs!(pairs, correlations, simplexes,
        kind::Symbol, target::Symbol, rk, d, stan, stan_pos;
        only_declaration::Union{Nothing,Symbol}=nothing, relation::Symbol=:identity,
        carrier::Union{Nothing,Symbol}=nothing, physical_value::Union{Nothing,Symbol}=nothing,
        context::Tuple=(), declaration_scope::Symbol=target, member_first::Bool=false)
    owned = Dict{String,BRMOutput}(String(o.name) => o for o in d.outputs
        if !isnothing(o.declaration) && o.declaration.target === target &&
            o.declaration.context == context && o.kind === :parameter)
    prefix = string(declaration_scope, ".")
    declarations = Symbol[]
    entries = Dict{Symbol,Vector{Any}}()
    for (rk_name, transform) in zip(_rk_layout_coordinate_names(rk),
            _rk_layout_coordinate_transforms(rk))
        startswith(String(rk_name), prefix) || continue
        scoped = _brm_transport_scoped(rk_name)
        isnothing(scoped) && continue
        declaration, index = scoped
        !isnothing(only_declaration) && declaration !== only_declaration && continue
        haskey(entries, declaration) || push!(declarations, declaration)
        push!(get!(entries, declaration, Any[]), (; name=rk_name, index, transform))
    end
    stan_declaration = carrier
    for declaration in declarations
        local_path = chop(String(declaration); head=length(prefix), tail=0)
        carrier = stan_declaration === nothing ?
            string(join((context..., target), "_"), "_", replace(local_path, '.' => '_')) :
            replace(String(stan_declaration), '.' => '_')
        output = get(owned, carrier, nothing)
        isnothing(output) && continue
        elements = sort(entries[declaration]; by=e -> reverse(e.index))
        transforms = unique(e.transform for e in elements)
        length(transforms) == 1 || error(
            "brm_coordinate_transport: RK declaration `$declaration` mixes layout " *
            "transforms $(Tuple(transforms))")
        address = (; kind, target, declaration)
        isempty(context) || (address = (; address..., scope=context))
        physical_value === nothing || (address = (; address..., value=physical_value))
        if only(transforms) === :simplex
            _brm_transport_simplex!(pairs, simplexes, address,
                [e.name for e in elements], declaration, output, stan)
        elseif only(transforms) === :lkj
            names = _brm_transport_elements(output, stan, address)
            length(names) == length(elements) || error(
                "brm_coordinate_transport: correlation factor $(address) has " *
                "$(length(elements)) RK and $(length(names)) Stan coordinates")
            K = (1 + isqrt(1 + 8length(names))) ÷ 2
            for (m, (element, stan_name)) in enumerate(zip(elements, names))
                push!(pairs, BRMCoordinatePair((; address..., index=(m,)),
                    element.name, stan_name, declaration, (m,), :cholesky))
            end
            push!(correlations, (; target, declaration, rk_declaration=declaration,
                stan_carrier=carrier, K))
        else
            _brm_transport_is_simplex(output) && error(
                "brm_coordinate_transport: SB simplex `$carrier` pairs with RK " *
                "declaration `$declaration` of layout transform `$(only(transforms))`")
            positions = Set(_brm_element_coordinates(output, stan))
            if member_first && _brm_transport_is_matrix_array(output)
                _brm_transport_matrix_array_pairs!(pairs, address, elements, declaration,
                    relation, output, positions, stan)
                continue
            end
            for element in elements
                stan_index = member_first ?
                    _brm_transport_member_index(output, element.index) : element.index
                isnothing(stan_index) && continue
                stan_name = isempty(stan_index) ? carrier :
                    string(carrier, ".", join(stan_index, "."))
                get(stan_pos, stan_name, 0) in positions || continue
                push!(pairs, BRMCoordinatePair((; address..., index=element.index),
                    element.name, stan_name, declaration, element.index, relation))
            end
        end
    end
    entries
end

function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:submodel}, record, rk, d, stan, stan_pos)
    first_generic, first_factor = length(pairs) + 1, length(correlations) + 1
    elements = _brm_transport_scoped_pairs!(pairs, correlations, simplexes,
        :submodel, record.target, rk, d, stan, stan_pos)
    metadata = get(record, :component, nothing)
    metadata === nothing && return nothing
    generic = first_generic:length(pairs)
    factors = first_factor:length(correlations)
    replay = d.plan.preproc[_brm_component_replay_key(record.target)].const_
    names = _BRMNameIndex(stan)
    index = (; paired=Set(pair.rk_declaration for pair in pairs), elements,
        names, stems=sort!(collect(keys(names.stems))), kinds=_output_kinds(d.stan),
        outputs=Set(output.name for output in d.stan.outputs),
        bindings=Set(keys(d.stan.model)), rk)
    blocks = (; pairs=BRMCoordinatePair[], correlations=NamedTuple[])
    _brm_transport_component_records!(pairs, blocks, simplexes, centered, metadata,
        replay.fitted, (record.target,), d, stan, index)
    # A random-effect block's semantic pairs supersede the generic scoped pairs
    # that matched some of its coordinates by name (its scales or factor).
    isempty(blocks.pairs) && return nothing
    rk_claimed = Set(pair.rk for pair in blocks.pairs)
    stan_claimed = Set(pair.stan for pair in blocks.pairs)
    factor_claimed = Set(factor.rk_declaration for factor in blocks.correlations)
    deleteat!(correlations,
        [i for i in factors if correlations[i].rk_declaration in factor_claimed])
    deleteat!(pairs, [i for i in generic
        if pairs[i].rk in rk_claimed || pairs[i].stan in stan_claimed])
    append!(pairs, blocks.pairs)
    append!(correlations, blocks.correlations)
    nothing
end

# The unconstrained Stan names a component call at `path` owns, in their
# unconstrained order and without the call prefix `<path>_`: the names its own
# SB descriptor knows. The sorted stems hold the call's names as one range.
function _brm_transport_call_names(index, path)
    prefix = string(join(path, "_"), "_")
    positions = Int[]
    for k in searchsortedfirst(index.stems, prefix):length(index.stems)
        stem = index.stems[k]
        startswith(stem, prefix) || break
        append!(positions, index.names.stems[stem])
    end
    sort!(positions)
    offset = ncodeunits(prefix)
    String[index.names.names[i][(offset + 1):end] for i in positions]
end

# A component call's SB descriptor in its parent's placement. The call's own
# `SBBRMI` is traced standalone, where nothing reads its returned values, so
# that trace draws its random-effect blocks in generated quantities; the parent
# samples them wherever it reads the call. A block's placement is therefore the
# parent's traced program's answer for the carrier under the call prefix.
struct _BRMCallDescriptor{P,S}
    plan::P
    stan::S
end
ranef_blocks(d::_BRMCallDescriptor) = _ranef_blocks(d.plan, d.stan)

_brm_call_descriptor(local_descriptor, parent_kinds, stan_prefix) =
    _BRMCallDescriptor(local_descriptor.plan, (; outputs=[
        (; name=o.name, kind=get(parent_kinds, Symbol(stan_prefix, o.name), o.kind))
        for o in local_descriptor.stan.outputs]))

# One component call's or record member's SB descriptor in its parent's
# placement: its own plan with outputs labelled from the parent's trace of
# `path`, never a standalone trace (which marks returned values as generated
# and fails when the body reads parent inputs).
function _brm_transport_call_descriptor(d::BRMDescriptor, plan, path,
        trace=_brm_call_trace(d.stan, path))
    outputs = _brm_call_outputs(plan, trace)
    BRMDescriptor(d.id, d.name, "", plan, trace, (), (), Tuple(outputs), (), (), ())
end

# Member-local view of an RK backend: its own plan for random-effect levels
# and its own coordinate names (with plate prefix and leading member index
# stripped) for local-element lookups in `_brm_transport_grouped_hsgp!`.
struct _BRMMemberRK{P}
    plan::P
    coordinate_names::Vector{Symbol}
end
_rk_layout_coordinate_names(rk::_BRMMemberRK) = rk.coordinate_names

function _brm_transport_member_rk_names(rk, declaration::Symbol, i::Int)
    prefix = string(declaration, ".")
    head = ncodeunits(prefix)
    names = Symbol[]
    for rk_name in _rk_layout_coordinate_names(rk)
        text = String(rk_name)
        startswith(text, prefix) || continue
        scoped = _brm_transport_scoped(Symbol(text[(head + 1):end]))
        isnothing(scoped) && continue
        local_decl, index = scoped
        !isempty(index) && first(index) == i || continue
        rest = Base.tail(index)
        push!(names, isempty(rest) ? local_decl :
            Symbol(local_decl, ".", join(rest, ".")))
    end
    names
end

# An HSGP term (ungrouped or grouped by `by = g`) declared inside a standalone
# component call pairs through the model-scope `Val(:hsgp)` matcher in the
# call's own SB plan and parent-traced placement, keeping `scope = path`.
function _brm_transport_component_hsgp!(blocks, simplexes, centered, record, rk,
        fitted, path, d, index)
    rk_prefix = string(join(path, "."), ".")
    stan_prefix = string(join(path, "_"), "_")
    declaration = Symbol(rk_prefix, record.declaration)
    stem = string(declaration, ".")
    any(n -> startswith(String(n), stem), _rk_layout_coordinate_names(rk)) ||
        return nothing
    scoped_record = merge(record, (; declaration))
    names = _brm_transport_call_names(index, path)
    local_pos = Dict{String,Int}(name => i for (i, name) in enumerate(names))
    global_name(name) = string(stan_prefix, name)
    call_descriptor = _brm_transport_call_descriptor(d, _brm_plan_of(fitted), path)
    local_pairs, local_correlations = BRMCoordinatePair[], NamedTuple[]
    local_centered = NamedTuple[]
    _brm_transport_pairs!(local_pairs, local_correlations, simplexes, local_centered,
        Val(:hsgp), scoped_record, rk, call_descriptor, names, local_pos)
    for pair in local_pairs
        push!(blocks.pairs, BRMCoordinatePair(
            merge((; kind=pair.address.kind, scope=path), pair.address),
            pair.rk, global_name(pair.stan), pair.rk_declaration, pair.rk_index,
            pair.relation, global_name(pair.stan_value)))
    end
    nothing
end

# A random-effect block a component call declares (plain or stratified) pairs
# exactly as one at model scope: the same `_brm_transport_pairs!` method, read
# against the call's own SB plan in its parent's placement, its prefix-free Stan
# names and its RK plan's grouping columns. Its pairs then take the call path, RK
# `<path>.<declaration>` and Stan `<path>_<name>`, and `scope = path` in their
# semantic addresses, so repeated calls with equal grouping labels stay apart.
function _brm_transport_component_block!(blocks, simplexes, centered, record, plan,
        local_descriptor, path, index)
    rk_prefix = string(join(path, "."), ".")
    stan_prefix = string(join(path, "_"), "_")
    scoped(::Nothing) = nothing
    scoped(name::Symbol) = Symbol(rk_prefix, name)
    scoped(names::Tuple) = map(scoped, names)
    global_name(name) = string(stan_prefix, name)
    fields = (:scale, :scales, :z, :L, :mixing)
    scoped_record = merge(record,
        (; (field => scoped(record[field]) for field in fields if haskey(record, field))...))
    names = _brm_transport_call_names(index, path)
    local_pos = Dict{String,Int}(name => i for (i, name) in enumerate(names))
    local_pairs, local_correlations = BRMCoordinatePair[], NamedTuple[]
    local_centered = NamedTuple[]
    call_descriptor = _brm_call_descriptor(local_descriptor, index.kinds, stan_prefix)
    _brm_transport_pairs!(local_pairs, local_correlations, simplexes, local_centered,
        Val(record.kind), scoped_record, (; plan), call_descriptor, names, local_pos)
    for pair in local_pairs
        push!(blocks.pairs, BRMCoordinatePair(
            merge((; kind=pair.address.kind, scope=path), pair.address),
            pair.rk, global_name(pair.stan), pair.rk_declaration, pair.rk_index,
            pair.relation, global_name(pair.stan_value)))
    end
    for factor in local_correlations
        push!(blocks.correlations, merge((; scope=path), factor,
            (; stan_carrier=global_name(factor.stan_carrier))))
    end
    for block in local_centered
        push!(centered, merge((; scope=path), block,
            (; stan=global_name.(block.stan), stan_values=global_name.(block.stan_values),
               stan_carrier=global_name(block.stan_carrier))))
    end
    nothing
end

# Component-owned cell and formula declarations retain the same semantic
# records as ordinary BRM declarations. Use those records and the SB binding
# inventory when the native submodel spelling alone does not pair a carrier.
function _brm_transport_component_records!(pairs, blocks, simplexes, centered, metadata,
        fitted, path, d, stan, index)
    submodel = _brm_submodel_entry(d, path)
    outputs_by_name = Dict(output.name => output for output in submodel.outputs)
    owned = Set(keys(outputs_by_name))
    declarations = Dict{Tuple{Symbol,Tuple},Vector{GenerativeDeclaration}}()
    for declaration in submodel.declarations
        push!(get!(Vector{GenerativeDeclaration}, declarations,
            (declaration.target, declaration.context)), declaration)
    end
    population_blocks = Dict{Symbol,Any}()
    local_descriptor = nothing
    for record in metadata.coordinates
        if record.kind === :submodel && get(record, :component, nothing) !== nothing
            replay = fitted.preproc[_brm_component_replay_key(record.target)].const_
            _brm_transport_component_records!(pairs, blocks, simplexes, centered,
                record.component, replay.fitted, (path..., record.target), d, stan, index)
            continue
        end
        if record.kind in (:ranef, :stratified_ranef)
            local_descriptor === nothing && (local_descriptor = brm_descriptor(fitted))
            _brm_transport_component_block!(blocks, simplexes, centered, record,
                metadata.plan, local_descriptor, path, index)
            continue
        end
        if record.kind === :hsgp
            _brm_transport_component_hsgp!(blocks, simplexes, centered, record,
                index.rk, fitted, path, d, index)
            continue
        end
        record.kind in (:cell_latent, :population) || continue
        declaration = Symbol(join((path..., record.declaration), "."))
        declaration in index.paired && continue
        if record.kind === :population
            local_descriptor === nothing && (local_descriptor = brm_descriptor(fitted))
            block = get!(population_blocks, record.predictor) do
                binding = _brm_transport_population_binding(local_descriptor, record.predictor)
                binding === nothing && _brm_transport_error(:unsupported_coverage,
                    "component population predictor $(Tuple((path..., record.predictor))) has no SB binding")
                binding.kind === :horseshoe && _brm_transport_error(:unsupported_coverage,
                    "brm_coordinate_transport: predictor `$(join((path..., record.predictor), "."))` " *
                    "of a component call has Horseshoe coefficients, which are not paired " *
                    "yet. A model-scope predictor's `effect(mu, x) ~ Horseshoe(...)` " *
                    "coefficients and a scalar `x ~ Horseshoe(...)` are.")
                binding.kind === :ordinary || _brm_transport_error(:unsupported_coverage,
                    "component population predictor $(Tuple((path..., record.predictor))) uses a $(binding.kind) prior scheme")
                # Resolve the sampled coefficient carrier locally, then add
                # call scope. The predictor's returned value is not this carrier.
                carrier = Symbol(join((path..., binding.output.name), "_"))
                output = outputs_by_name[carrier]
                output.kind === :parameter || error("component population carrier is not a parameter")
                labels = Dict(label => i for (i, label) in enumerate(binding.labels))
                length(labels) == length(binding.labels) || error("component population labels are not unique")
                names = stan[_brm_element_coordinates(output, index.names)]
                length(names) == length(labels) || error("component population carrier has inconsistent labels")
                (; labels, names)
            end
            position = block.labels[record.coefficient]
            element_index = get(record, :index, ())
            rk_name = isempty(element_index) ? declaration : Symbol(declaration, ".", join(element_index, "."))
            push!(pairs, BRMCoordinatePair((; kind=:population, scope=path,
                    predictor=record.predictor, coefficient=record.coefficient),
                rk_name, block.names[position], declaration, element_index, :identity))
        else
            local_declaration = only(declarations[(record.name, (record.kernel,))])
            local_name = _brm_stan_name(local_declaration)
            get(record, :bijection, nothing) === nothing ||
                (local_name = _brm_total_coordinates_name(local_name))
            resolved = Symbol(join((path..., local_name), "_"))
            carriers = _brm_binding_carriers(d.stan, index.outputs,
                index.bindings, resolved, owned)
            outputs = [outputs_by_name[name] for name in carriers]
            output = outputs[only(_brm_carrier_indices(outputs, o -> o.kind === :parameter))]
            names = stan[_brm_element_coordinates(output, index.names)]
            elements = sort(index.elements[declaration]; by=e -> reverse(e.index))
            length(names) == length(elements) || _brm_transport_error(:parameterization_mismatch,
                "component cell latent $(Tuple((path..., record.name))) has unequal coordinate counts")
            relation = get(record, :bijection, nothing) === nothing ? :identity : :shares
            for (element, stan_name) in zip(elements, names)
                push!(pairs, BRMCoordinatePair((; kind=:cell_latent, scope=path,
                    name=record.name, index=element.index), element.name, stan_name,
                    declaration, element.index, relation))
            end
        end
    end
    nothing
end

# A plate cell's component call, such as one member of a component repeated
# over records. Its declarations pair by their scoped spelling, and a
# collection member's population coefficients and random effects by meaning,
# which supersedes a spelling match of the same coordinates.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:cell_component}, record, rk, d, stan, stan_pos)
    first_generic = length(pairs) + 1
    _brm_transport_scoped_pairs!(pairs, correlations, simplexes,
        :submodel, record.name, rk, d, stan, stan_pos;
        context=(record.kernel,), declaration_scope=record.declaration, member_first=true)
    members = _brm_transport_member_population(record, d, stan, stan_pos)
    _brm_transport_member_blocks!(members, record, rk, d, stan)
    isempty(members) && return nothing
    rk_claimed = Set(pair.rk for pair in members)
    stan_claimed = Set(pair.stan for pair in members)
    deleteat!(pairs, [i for i in first_generic:length(pairs)
        if pairs[i].rk in rk_claimed || pairs[i].stan in stan_claimed])
    append!(pairs, members)
    nothing
end

# View one member's sampled carriers in the namespace and shapes of its own
# plan. The parent's descriptor owns placement and member slices: tracing a
# member alone would mark returned effects as generated, and can fail when it
# reads a margin supplied by the parent. Rectangular carriers drop the member
# index; segmented vectors use the member's recorded segment boundaries.
function _brm_transport_member_names(call, stan)
    prefix = string(join(call.native_path, "_"), "_")
    names, global_names = String[], String[]
    outputs = NamedTuple[]
    for output in call.outputs
        startswith(String(output.name), prefix) || continue
        local_name = chop(String(output.name); head=length(prefix), tail=0)
        push!(outputs, (; name=Symbol(local_name), kind=output.kind))
        output.kind === :parameter || continue
        for position in _brm_member_element_coordinates(output, stan)
            name = string(stan[position])
            index = Tuple(parse.(Int, split(name, '.')[2:end]))
            local_index = if !isnothing(output.segments) && length(index) == 1
                segment = _brm_member_positions(output.member, output.segments)
                (only(index) - first(segment) + 1,)
            else
                Base.front(index)
            end
            push!(names, isempty(local_index) ? local_name :
                string(local_name, ".", join(local_index, ".")))
            push!(global_names, name)
        end
    end
    (; names, global_names, outputs)
end

# Reuse the model-scope block and HSGP matchers on each member's own plans,
# then attach its key and its leading RK cell index. No level, basis weight or
# margin is inferred from the flattened Stan position.
function _brm_transport_member_blocks!(pairs, record, rk, d, stan)
    member_kinds = (:ranef, :hsgp)
    any(r -> r.kind in member_kinds, get(record, :members, ())) || return nothing
    axis = get(_brm_collection_paths(d.plan.parent), (record.kernel, record.name), nothing)
    axis === nothing && return nothing
    fits = _brm_member_fits(d, axis)
    plans = record.member_plans
    fits !== nothing && length(fits) == length(plans) == length(axis.keys) ||
        _brm_transport_error(:unsupported_coverage,
            "brm_coordinate_transport: collection `$(axis.collection)` has no matching " *
            "per-member plans for its member blocks")
    has_hsgp = any(r -> r.kind === :hsgp, get(record, :members, ()))
    level_tables = Dict{Symbol,Any}()
    if has_hsgp
        bound = nothing
        for t in get(record, :member_levels, ())
            bound === nothing && (bound = rk_bound_data(rk))
            haskey(bound, t.level_set) && (level_tables[t.block] = bound[t.level_set])
        end
    end
    adaptive = get(record, :member_adaptive, ())
    call_traces = Dict{Tuple,Any}()
    for (i, key) in enumerate(axis.keys)
        scope = (axis.collection, key)
        call = _brm_submodel_entry(d, scope)
        local_names = _brm_transport_member_names(call, stan)
        local_pos = Dict(name => j for (j, name) in enumerate(local_names.names))
        global_name(name) = local_names.global_names[local_pos[name]]
        plan = _brm_plan_of(fits[i])
        ranef_descriptor = _BRMCallDescriptor(plan, (; local_names.outputs))
        hsgp_descriptor = nothing
        member_rk = has_hsgp ?
            _BRMMemberRK(plans[i], _brm_transport_member_rk_names(rk, record.declaration, i)) :
            (; plan=plans[i])
        member_roots = has_hsgp ?
            Set(_rk_record_root(name) for name in member_rk.coordinate_names) : nothing
        own_records = i <= length(adaptive) ?
            _rk_strip_adaptive_records!(copy(adaptive[i].coordinates)) : record.members
        local_pairs, local_factors = BRMCoordinatePair[], NamedTuple[]
        local_centered = NamedTuple[]
        for r in own_records
            r.kind in member_kinds || continue
            if r.kind === :hsgp
                _rk_record_in_layout(r, member_roots) || continue
                if r.grouped
                    levels = get(level_tables, r.declaration, nothing)
                    levels === nothing || (r = (; r..., levels=levels[i]))
                end
                if hsgp_descriptor === nothing
                    call_trace = get!(call_traces, call.native_path) do
                        _brm_call_trace(d.stan, call.native_path)
                    end
                    hsgp_descriptor = _brm_transport_call_descriptor(d, plan,
                        call.native_path, call_trace)
                end
                _brm_transport_pairs!(local_pairs, local_factors, NamedTuple[],
                    local_centered, Val(:hsgp), r, member_rk, hsgp_descriptor,
                    local_names.names, local_pos)
            else
                _brm_transport_pairs!(local_pairs, local_factors, NamedTuple[],
                    local_centered, Val(r.kind), r, member_rk, ranef_descriptor,
                    local_names.names, local_pos)
            end
        end
        isempty(local_centered) || _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: member $scope has a centered SB block")
        isempty(local_factors) || _brm_transport_error(:unsupported_coverage,
            "brm_coordinate_transport: member $scope samples a correlation factor")
        for pair in local_pairs
            declaration = Symbol(record.declaration, ".", pair.rk_declaration)
            index = (i, pair.rk_index...)
            push!(pairs, BRMCoordinatePair(merge((; scope), pair.address),
                Symbol(declaration, ".", join(index, ".")), global_name(pair.stan),
                declaration, index, pair.relation, global_name(pair.stan_value)))
        end
    end
    nothing
end

# The member's fit records each block and its coding, including factors
# computed from record fields. RK addresses a factor by its source column.
function _brm_transport_member_factors(plan, rk_plan, factors, scope)
    predictors = Set(r.predictor for r in factors)
    options = Dict{Tuple{Symbol,Symbol},NamedTuple}()
    for p in _rk_regression(rk_plan).predictors, term in p.terms
        p.name in predictors && term.kind === :factor || continue
        key = (p.name, term.addressee)
        haskey(options, key) && error(
            "brm_coordinate_transport: member $scope has multiple RK factors for $key")
        options[key] = term.options
    end
    blocks = Dict{Tuple{Symbol,Symbol},NamedTuple}()
    for entry in _brm_population_effect_entries(plan.parent)
        entry.logical in predictors || continue
        for fitted in _brm_categorical_effect_entries(plan, entry.logical, entry.link)
            key = (entry.logical, fitted.predictor)
            haskey(blocks, key) && error(
                "brm_coordinate_transport: member $scope has multiple categorical blocks for $key")
            blocks[key] = fitted
        end
    end
    (; options, blocks)
end

function _brm_transport_member_categorical(call, scope, fitted, stan_pos)
    carrier = _brm_categorical_carrier(fitted.emitted)
    output = _brm_member_population_carrier(call, (; carrier), scope, "brm_coordinate_transport")
    output.kind === :parameter || _brm_transport_error(:unsupported_coverage,
        "brm_coordinate_transport: member $scope categorical carrier `$(output.name)` " *
        "is not a sampled parameter")
    coordinates = Int[]
    for j in eachindex(fitted.nonreference_levels)
        index = _brm_transport_member_index(output, (output.member, j))
        position = isnothing(index) ? nothing :
            get(stan_pos, string(output.name, ".", join(index, ".")), nothing)
        isnothing(position) && error(
            "brm_coordinate_transport: member $scope categorical carrier `$(output.name)` " *
            "has no Stan coordinate for element $j")
        push!(coordinates, position)
    end
    (; fitted..., coordinates)
end

# A collection member's population coefficients. RK declares them in the
# member's program and indexes the cell's copy by member first. StanBlocks
# puts the member last or packs unequal vectors end to end. Coefficients pair
# by design label or fitted factor level within that member.
function _brm_transport_member_population(record, d, stan, stan_pos)
    pairs = BRMCoordinatePair[]
    population = NamedTuple[r for r in get(record, :members, ()) if r.kind === :population]
    factors = [r for r in get(record, :members, ()) if r.kind === :population_block]
    isempty(population) && isempty(factors) && return pairs
    path = (record.kernel, record.name)
    axis = get(_brm_collection_paths(d.plan.parent), path, nothing)
    axis === nothing && return pairs
    fits = _brm_member_fits(d, axis)
    fits === nothing && _brm_transport_error(:unsupported_coverage,
        "brm_coordinate_transport: collection `$(axis.collection)` declares population " *
        "coefficients in its members but has no per-member SB fit")
    caller = "brm_coordinate_transport"
    for (i, key) in enumerate(axis.keys)
        scope = (axis.collection, key)
        call = _brm_submodel_entry(d, scope)
        scalars = isempty(factors) ? population : copy(population)
        categorical = isempty(factors) ? nothing :
            _brm_transport_member_factors(_brm_plan_of(fits[i]), record.member_plans[i],
                factors, scope)
        for r in factors
            address = (r.predictor, r.coefficient)
            options = categorical.options[address]
            fitted = get(categorical.blocks, address, nothing)
            if isnothing(fitted)
                # SB puts plain string indicators in the shared population design.
                for (j, label) in enumerate(options.labels)
                    push!(scalars, (; r.predictor, r.declaration, coefficient=label, index=(j,)))
                end
            else
                resolved = _brm_transport_member_categorical(call, scope, fitted, stan_pos)
                local_record = (; r.predictor, r.coefficient, options.coding, options.level_values)
                _brm_transport_categorical!(pairs, local_record, resolved, stan;
                    scope, declaration=Symbol(record.declaration, ".", r.declaration), prefix=(i,))
            end
        end
        blocks = Dict{Symbol,Any}()
        for r in scalars
            block = get!(blocks, r.predictor) do
                binding = _brm_member_population_block(fits[i], r.predictor, scope, caller)
                binding.kind === :ordinary || _brm_transport_error(:unsupported_coverage,
                    "brm_coordinate_transport: member $scope population predictor " *
                    "`$(r.predictor)` uses a $(binding.kind) prior scheme")
                output = _brm_member_population_carrier(call, binding, scope, caller)
                elements = _brm_member_element_coordinates(output, stan)
                length(elements) == length(binding.labels) || error(
                    "brm_coordinate_transport: member $scope population carrier " *
                    "`$(output.name)` has $(length(binding.labels)) labels but " *
                    "$(length(elements)) Stan coordinates")
                names = Dict(zip(binding.labels, stan[elements]))
                length(names) == length(binding.labels) || _brm_transport_error(:unsupported_coverage,
                    "brm_coordinate_transport: member $scope population carrier " *
                    "`$(output.name)` has duplicate coefficient labels")
                names
            end
            haskey(block, r.coefficient) || _brm_transport_error(:unsupported_coverage,
                "brm_coordinate_transport: member $scope coefficient " *
                "`$(r.coefficient)` of `$(r.predictor)` is absent from the SB labels " *
                "$(Tuple(keys(block)))")
            declaration = Symbol(record.declaration, ".", r.declaration)
            index = (i, get(r, :index, ())...)
            push!(pairs, BRMCoordinatePair((; kind=:population, scope,
                    predictor=r.predictor, coefficient=r.coefficient),
                Symbol(declaration, ".", join(index, ".")), block[r.coefficient],
                declaration, index, :identity))
        end
    end
    pairs
end

# A stratified `gr(g, by=b)` block: each stratum's scales and correlation
# factor, paired by stratum label and margin, and, as for a plain block, one
# standardized draw per (level, margin), paired by level label. RK holds the
# scales as the `levels(b) × K` matrix `tau` (or one `tau_<k>[levels(b)]` per
# margin when the margins' laws differ) and the factors as the
# `K × K × levels(b)` array `L` (`_rk_ast_stratified_group_component!`). SB
# samples the `matrix<lower=0>[K, S]` scales `<binding>_tau_s_tau` and the
# `array[S] cholesky_factor_corr[K]` factors `<binding>_L_s_L`, whose names do
# not follow their storage order (`_adaptive_stratum_cholesky`); its
# stratified families are always non-centered.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:stratified_ranef}, record, rk, d, stan, stan_pos)
    (; block, margins) = _brm_transport_ranef_block(d, record)
    spec = _RANEF_FAMILIES[block.family]
    K = length(record.margins)
    sb_margin = _brm_transport_sb_margins(record, block, margins)
    strata = _brm_ranef_strata(d, block, "brm_coordinate_transport").strata
    rk_strata = _rk_grouping_levels(rk.plan.columns[record.by])
    length(rk_strata) == length(strata) || error(
        "brm_coordinate_transport: `by` column `$(record.by)` of block " *
        "`$(block.binding)` has $(length(rk_strata)) RK and $(length(strata)) SB strata")
    sb_stratum = map(rk_strata) do label
        h = findall(l -> isequal(_brm_transport_level(l), _brm_transport_level(label)),
            strata)
        length(h) == 1 || error(
            "brm_coordinate_transport: stratum $(repr(label)) of `$(record.by)` " *
            "matches $(length(h)) SB strata")
        only(h)
    end
    base = (; group=record.group, id=record.id, by=record.by)
    tau = string(block.binding, "_", _adaptive_stratum_carrier(spec, :scale))
    for (s, label) in enumerate(rk_strata), (k, margin) in enumerate(record.margins)
        address = (; kind=:ranef_scale, base..., stratum=_brm_transport_level(label), margin)
        rk_name, rk_decl, rk_index = isnothing(record.scales) ?
            (Symbol(record.scale, ".", s, ".", k), record.scale, (s, k)) :
            (Symbol(record.scales[k], ".", s), record.scales[k], (s,))
        push!(pairs, BRMCoordinatePair(address, rk_name, _brm_stan_name(stan_pos,
                string(tau, ".", sb_margin[k], ".", sb_stratum[s]), address),
            rk_decl, rk_index, :identity))
    end
    positions = ranef_coordinates(block, stan)
    _brm_transport_each_level(rk, record, block) do g, h, level
        for (k, margin) in enumerate(record.margins)
            push!(pairs, BRMCoordinatePair((; kind=:ranef_z, base..., level, margin),
                Symbol(record.z, ".", g, ".", k), stan[positions[sb_margin[k], h]],
                record.z, (g, k), :identity))
        end
    end
    isnothing(record.L) && return
    carrier = _adaptive_stratum_carrier(spec, :correlation_cholesky)
    stan_factor = _adaptive_stratum_cholesky(stan_pos, block.binding, carrier,
        length(strata), K)
    for (s, label) in enumerate(rk_strata)
        stratum = _brm_transport_level(label)
        for m in 1:(K * (K - 1)) ÷ 2
            address = (; kind=:ranef_correlation, base..., stratum,
                margins=record.margins, index=m)
            push!(pairs, BRMCoordinatePair(address, Symbol(record.L, ".", m, ".", s),
                stan[stan_factor[sb_stratum[s]][m]], record.L, (m, s), :cholesky))
        end
        push!(correlations, (; base..., stratum, margins=record.margins,
            rk_declaration=record.L, rk_index=(:, :, s),
            stan_carrier=string(block.binding, "_", carrier),
            stan_index=(sb_stratum[s],), K))
    end
end

# A missing-value completion's sampled entries pair with SB's same-named
# missing entries. A part RK standardizes by its law's location and scale
# (`completions = :noncentered`) samples standard normal draws `z` where SB
# samples the values; each draw pairs with SB's entry of the same position as a
# `:completion` pair (`_brm_transport_completions`). The grouped entries of
# `mi(x)::shares(total, rows)`: RK's joint latent holds the entries, SB's
# carrier the same coordinates. Non-centered, RK's standard normal draws
# `z_shares` are those coordinates too.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:missing_value}, record, rk, d, stan, stan_pos)
    shares = get(record, :bijection, nothing) === :shares
    bounded = get(record, :carrier, nothing)
    standardized = get(record, :standardized, nothing)
    standardized === nothing ||
        _brm_transport_completion_space(d, record.target, standardized)
    _brm_transport_scoped_pairs!(pairs, correlations, simplexes,
        :missing_value, record.target, rk, d, stan, stan_pos;
        only_declaration=record.declaration,
        relation=shares ? :grouped_shares : bounded !== nothing ? :bounded_completion :
            standardized === nothing ? :identity : :completion,
        carrier=shares ? Symbol(record.target, ".y_shares") :
            standardized === nothing ? bounded : standardized.value,
        physical_value=bounded)
end

# A standardized part moves as `s = location .+ scale .* z`, where `s` is SB's
# unconstrained entry: the value itself under a `Normal` law (an unbounded
# vector), its log under `LogNormal` (`lower = 0`).
function _brm_transport_completion_space(d, target, standardized)
    carrier = Symbol(replace(String(standardized.value), '.' => '_'))
    outputs = [o for o in d.outputs if o.name === carrier && o.kind === :parameter &&
        !isnothing(o.declaration) && o.declaration.target === target]
    # No sampled SB carrier: nothing pairs, so the validator names the draws.
    isempty(outputs) && return nothing
    constraints = only(outputs).constraints
    expected = standardized.law === LogNormal ? (:lower,) : ()
    keys(constraints) == expected && (isempty(expected) || iszero(constraints.lower)) ||
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: completion `$target` draws " *
            "`$(standardized.value)` under a `$(standardized.law)` law, but SB " *
            "declares its entries `$carrier` with constraints $(constraints); its " *
            "unconstrained entries are not `location .+ scale .* z`")
    nothing
end

# Each standardized completion part, from its record and its `:completion`
# pairs: its RK draws and SB entries in element order and the scoped names of
# its location, scale and value, which `_BRMCompletionLaws` reads at a point.
function _brm_transport_completions(records, pairs)
    blocks = NamedTuple[]
    for record in records
        record.kind === :missing_value || continue
        standardized = get(record, :standardized, nothing)
        standardized === nothing && continue
        members = sort([p for p in pairs if p.relation === :completion &&
            p.rk_declaration === record.declaration]; by=p -> p.rk_index)
        # Nothing paired: the validator names the draws.
        isempty(members) && continue
        [p.rk_index for p in members] == [(i,) for i in eachindex(members)] || error(
            "brm_coordinate_transport: internal: completion `$(record.declaration)` " *
            "pairs draws $(Tuple(p.rk for p in members)), not one per entry")
        push!(blocks, (; target=record.target, rk_declaration=record.declaration,
            stan_carrier=replace(String(standardized.value), '.' => '_'),
            standardized.location, standardized.scale, standardized.value,
            standardized.law, rk=[p.rk for p in members], stan=[p.stan for p in members],
            stan_values=[p.stan_value for p in members]))
    end
    blocks
end

# The Stan declaration type and RK layout transform of each vector family the
# shared emitter declares. Within a family both backends use the same
# transform (an ordered vector's first element, then log increments), so
# its free coordinates are equal; a simplex moves as a `:simplex` block.
# A declared vector (`x[1:n] .~ law`) samples each element under its scalar
# law, with the transform an authored scalar of that law has on both
# backends; `nothing` asks only that every element shares it.
const _BRM_TRANSPORT_VECTOR_FAMILIES = Dict(
    :ordered_normal => ("ordered", :ordered),
    :vector_normal => ("vector", :identity),
    :elementwise => ("vector", nothing),
    :simplex_dirichlet => ("simplex", :simplex))

# A vector parameter — a response's cutpoints or thresholds, an authored
# `Dirichlet` simplex, or a declared `x[1:n] .~ law` vector — keeps its
# declaration name on both backends, like a scalar, and pairs element by
# element with the same-named SB draw carrier. A declaration with no such
# carrier stays unpaired, so the validator names it.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:vector}, record, rk, d, stan, stan_pos)
    declaration = record.declaration
    idxs = _brm_carrier_indices(d.outputs,
        o -> o.name === declaration && !isnothing(o.declaration) &&
            o.declaration.target === declaration)
    isempty(idxs) && return
    length(idxs) == 1 || error(
        "brm_coordinate_transport: vector `$declaration` matches $(length(idxs)) " *
        "SB draw carriers; expected one")
    output = d.outputs[only(idxs)]
    haskey(_BRM_TRANSPORT_VECTOR_FAMILIES, record.family) ||
        _brm_transport_error(:unsupported_coverage,
            "brm_coordinate_transport: RK `$(record.family)` vector `$declaration` " *
            "is not paired yet; covered are " *
            join(("`$f`" for f in sort!(collect(keys(_BRM_TRANSPORT_VECTOR_FAMILIES)))), ", "))
    stan_type, transform = _BRM_TRANSPORT_VECTOR_FAMILIES[record.family]
    address = (; kind=:vector, declaration)
    string(output.type) == stan_type || _brm_transport_error(:parameterization_mismatch,
        "brm_coordinate_transport: RK `$(record.family)` vector `$declaration` " *
        "pairs with SB `$(output.type)` carrier `$(output.name)`; the two " *
        "transforms differ, so their coordinates are not a permutation")
    elements = Pair{Int,Symbol}[]
    for (rk_name, rk_transform) in zip(_rk_layout_coordinate_names(rk),
            _rk_layout_coordinate_transforms(rk))
        scoped = _brm_transport_scoped(rk_name)
        !isnothing(scoped) && first(scoped) === declaration &&
            length(last(scoped)) == 1 || continue
        isnothing(transform) && (transform = rk_transform)
        rk_transform === transform || error(
            "brm_coordinate_transport: internal: RK `$(record.family)` vector " *
            "`$declaration` has layout transform `$rk_transform`")
        push!(elements, only(last(scoped)) => rk_name)
    end
    sort!(elements; by=first)
    first.(elements) == 1:length(elements) || error(
        "brm_coordinate_transport: RK vector `$declaration` has element " *
        "coordinates $(Tuple(first.(elements))), not 1:$(length(elements))")
    rk_names = last.(elements)
    # A one-element simplex or an empty threshold vector has no free coordinate.
    isempty(rk_names) && isempty(_brm_element_coordinates(output, stan)) && return
    if transform === :simplex
        _brm_transport_simplex!(pairs, simplexes, address, rk_names, declaration,
            output, stan)
        return
    end
    names = stan[_brm_element_coordinates(output, stan)]
    length(names) == length(rk_names) || error(
        "brm_coordinate_transport: vector $(address) has $(length(rk_names)) RK " *
        "and $(length(names)) Stan coordinates")
    for (j, (rk_name, stan_name)) in enumerate(zip(rk_names, names))
        push!(pairs, BRMCoordinatePair((; address..., index=j), rk_name, stan_name,
            declaration, (j,), :identity))
    end
end

# `Ordinal(...; per_threshold=...)` coefficients: RK's `terms × stages` matrix
# and SB's `stages`-array of `terms`-vectors hold the same independent
# coefficient per (stage, term), paired by those positions. Stan stores the
# array stage-major — element `[s][t]` at block offset `(s-1)T + t` — which is
# also RK's column-major `(t, s)` order, while BridgeStan's names enumerate the
# block stage-fastest; each pair keeps the unconstrained name at its true
# position and the constrained `<carrier>.<s>.<t>` for the physical check.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:threshold_coefficients}, record, rk, d, stan, stan_pos)
    declaration = record.declaration
    idxs = _brm_carrier_indices(d.outputs,
        o -> o.name === declaration && !isnothing(o.declaration) &&
            o.declaration.target === declaration)
    isempty(idxs) && return
    length(idxs) == 1 || error(
        "brm_coordinate_transport: threshold coefficients `$declaration` match " *
        "$(length(idxs)) SB draw carriers; expected one")
    output = d.outputs[only(idxs)]
    T, S = length(record.terms), record.stages
    string(output.type) == "vector" && length(output.size) == 2 ||
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: RK threshold coefficients `$declaration` " *
            "pair with SB `$(output.type)$(output.size)` carrier, not a " *
            "stages-array of term vectors")
    positions = sort(_brm_element_coordinates(output, stan))
    n = S * T
    n == 0 && isempty(positions) && return
    positions == positions[1]:(positions[1] + n - 1) || error(
        "brm_coordinate_transport: SB threshold coefficients `$declaration` " *
        "occupy Stan positions $(positions); expected $n contiguous ones " *
        "($S stages × $T terms)")
    for s in 1:S, t in 1:T
        address = (; kind=:threshold_coefficient, response=record.response,
            stage=s, term=record.terms[t])
        push!(pairs, BRMCoordinatePair(address, Symbol(declaration, ".", t, ".", s),
            stan[positions[1] + (s - 1) * T + t - 1], declaration, (t, s), :identity,
            string(declaration, ".", s, ".", t)))
    end
end

# A cell latent (`x ~ Law(...)` on a bare `@plate` cell name): RK declares it
# under its authored name, one draw per cell or one array per cell; SB as one
# ragged carrier its descriptor addresses by that name. Both hold the draws cell
# after cell, entry after entry (column-major within a cell), under the same
# law's transform. A `T::shares(total)` latent is one joint draw per cell on RK,
# whose packed block is SB's carrier `T_coordinates` of that cell.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:cell_latent}, record, rk, d, stan, stan_pos)
    output = brm_output(d, get(record, :bijection, nothing) === nothing ?
        record.name : _brm_total_coordinates_name(record.name))
    names = stan[_brm_element_coordinates(output, stan)]
    elements = Tuple{Tuple,Symbol}[]
    for rk_name in _rk_layout_coordinate_names(rk)
        scoped = _brm_transport_scoped(rk_name)
        !isnothing(scoped) && first(scoped) === record.declaration || continue
        push!(elements, (last(scoped), rk_name))
    end
    length(names) == length(elements) || _brm_transport_error(:parameterization_mismatch,
        "brm_coordinate_transport: cell latent `$(record.name)` has " *
        "$(length(elements)) RK and $(length(names)) Stan coordinates")
    relation = get(record, :bijection, nothing) === nothing ? :identity : :shares
    for ((index, rk_name), stan_name) in zip(elements, names)
        push!(pairs, BRMCoordinatePair((; kind=:cell_latent, name=record.name, index),
            rk_name, stan_name, record.declaration, index, relation))
    end
end

# An entry of an RK constrained value: a cell latent holding one array per
# cell is read cell first, then within that cell's array.
_brm_rk_value_entry(value, index) = value[index...]
_brm_rk_value_entry(value::AbstractVector{<:AbstractArray}, index) =
    value[first(index)][Base.tail(index)...]

function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{kind}, record, rk, d, stan, stan_pos) where {kind}
    error("brm_coordinate_transport: internal: no pairing for RK record kind `$kind`")
end

"""
    brm_rk_to_stan(t::BRMCoordinateTransport, v) -> Vector
    brm_stan_to_rk(t::BRMCoordinateTransport, v) -> Vector

Move an unconstrained point, or a gradient with respect to it, between the RK
and Stan coordinate orders of a transport without centered blocks,
standardized completions or separated fields (simplexes, whose coordinates are
equal on both sides, are fine). Both are the same permutation: each pair has
equal unconstrained values, so a Stan gradient maps back to RK order exactly as
the point does. A transport with centered blocks, standardized completions or
separated fields refuses both, since its points and gradients move
differently; use [`brm_rk_point_to_stan`](@ref), [`brm_stan_point_to_rk`](@ref)
and [`brm_stan_gradient_to_rk`](@ref). Neither function mutates `v`.
"""
function brm_rk_to_stan(t::BRMCoordinateTransport, v::AbstractVector)
    _brm_transport_permutation_only(t, "brm_rk_to_stan")
    _brm_rk_order_to_stan(t, v)
end

function brm_stan_to_rk(t::BRMCoordinateTransport, v::AbstractVector)
    _brm_transport_permutation_only(t, "brm_stan_to_rk")
    _brm_stan_order_to_rk(t, v)
end

_brm_transport_permutation_only(t, caller) =
    isempty(t.centered) && isempty(t.completions) && isempty(t.fields) || error(
    "$caller: this transport pairs " *
    "$(length(t.centered)) centered block(s), $(length(t.completions)) " *
    "standardized completion(s) and $(length(t.fields)) separated car field(s), " *
    "whose points and gradients do not " *
    "move by one permutation. Use `brm_rk_point_to_stan` / " *
    "`brm_stan_point_to_rk` for points, `brm_stan_gradient_to_rk` for gradients " *
    "and `brm_stan_logdensity_to_rk` for log densities.")

function _brm_rk_order_to_stan(t, v)
    length(v) == length(t.rk_names) || error(
        "brm_coordinate_transport: got $(length(v)) values for " *
        "$(length(t.rk_names)) RK coordinates")
    v[t.permutation]
end

function _brm_stan_order_to_rk(t, v)
    length(v) == length(t.stan_names) || error(
        "brm_coordinate_transport: got $(length(v)) values for " *
        "$(length(t.stan_names)) Stan coordinates")
    out = similar(v)
    for (stan_i, rk_i) in enumerate(t.permutation)
        out[rk_i] = v[stan_i]
    end
    out
end

# A centered block's effect factor `C = diag(tau) * L` at RK coordinates `u`,
# with `tau` and `L`: the scales are `exp` of their coordinates, and RK and
# Stan share the `cholesky_factor_corr` transform of the free values.
function _brm_centered_factor(block, u::AbstractVector)
    tau = _brm_centered_scales(block, exp.(u[block.scale_positions]))
    L = isnothing(block.known_L) ?
        _adaptive_cholesky_corr(u[block.cholesky_positions], block.K) : block.known_L
    tau .* L, tau, L
end

# A centered block's scale of every margin from those of its sampled margins
# `scale_margins`; a known margin holds its value.
function _brm_centered_scales(block, sampled::AbstractVector)
    length(sampled) == block.K && return sampled
    tau = Vector{promote_type(eltype(sampled), Float64)}(undef, block.K)
    for (k, value) in enumerate(block.known_scales)
        isnothing(value) || (tau[k] = value)
    end
    tau[block.scale_margins] = sampled
    tau
end

# Each level's multiplier of `C`: `sqrt(w)` for a Student-t block, whose
# weights' coordinates are `log(w)`, and `1` otherwise.
_brm_centered_level_scales(block, u::AbstractVector) =
    isempty(block.mixing_positions) ? ones(eltype(u), block.G) :
        exp.(u[block.mixing_positions] ./ 2)

# `log |det(d b / d z)|` of a centered block at RK coordinates `u`: each of its
# `G` levels maps `z -> s * C * z` with a triangular `C` and its multiplier
# `s` (`_brm_centered_level_scales`).
_brm_centered_logjacobian(block, u::AbstractVector) =
    block.G * sum(log, diag(first(_brm_centered_factor(block, u)))) +
    block.K * sum(log, _brm_centered_level_scales(block, u))

# `J' * GL` for `L = _adaptive_cholesky_corr(raw, K)`, where `GL` is a gradient
# with respect to the entries of `L`. Row `i` holds `L[i, j] = s[j] * z[j]` for
# `j < i` and `L[i, i] = s[i]`, with `z[j] = tanh(raw[p])`, `s[1] = 1` and
# `s[j + 1] = s[j] * sqrt(1 - z[j]^2)`; each row is reversed from its diagonal.
function _brm_cholesky_corr_pullback(raw::AbstractVector, K::Int, GL::AbstractMatrix)
    out = zeros(promote_type(float(eltype(raw)), eltype(GL)), length(raw))
    p = 0
    for i in 2:K
        z = tanh.(raw[(p + 1):(p + i - 1)])
        w = sqrt.(1 .- z .* z)
        s = cumprod(vcat(one(eltype(w)), w))
        gs = GL[i, i]
        for j in (i - 1):-1:1
            out[p + j] = (GL[i, j] * w[j] - gs * z[j]) * s[j] * w[j]
            gs = gs * w[j] + GL[i, j] * z[j]
        end
        p += i - 1
    end
    out
end

# Adds a centered block's pullback to `out`, the permuted Stan gradient `g`:
# the effects `B = C * Z * diag(s)` pull back to `C' * dB * diag(s)` on the
# standardized draws and to the block's scale, correlation and (Student-t)
# mixing-weight coordinates, plus the gradient of its log-Jacobian
# `G * (sum(log, tau) + sum(log, diag(L))) + K * sum(log, s)`.
function _brm_centered_pullback!(out, block, u::AbstractVector, g::AbstractVector)
    C, tau, L = _brm_centered_factor(block, u)
    s = transpose(_brm_centered_level_scales(block, u))
    Z = u[block.rk_positions]
    dB = g[block.stan_positions] .* s
    B = C * Z
    out[block.rk_positions] = transpose(C) * dB
    # `d B[k, h] / d log(tau[k]) == B[k, h]`, for the sampled margins.
    out[block.scale_positions] .+= (vec(sum(dB .* B; dims=2)) .+ block.G)[block.scale_margins]
    # `d B[k, h] / d log(w[h]) == B[k, h] / 2`, with `s = sqrt(w)`.
    isempty(block.mixing_positions) ||
        (out[block.mixing_positions] .+= vec(sum(dB .* B; dims=1)) ./ 2 .+ block.K / 2)
    isempty(block.cholesky_positions) && return out
    # `d B[i, h] / d L[i, j] == s[h] * tau[i] * Z[j, h]`; `d log(L[i, i]) == 1 / L[i, i]`.
    GL = (tau .* dB) * transpose(Z)
    for i in 1:block.K
        GL[i, i] += block.G / L[i, i]
    end
    out[block.cholesky_positions] .+= _brm_cholesky_corr_pullback(
        u[block.cholesky_positions], block.K, GL)
    out
end

# A standardized completion's location and scale at a point, each a number or
# one value per entry, and the scale broadcast over the part's entries.
function _brm_completion_law(laws, block)
    location, scale = laws[block.location], laws[block.scale]
    n = length(block.rk_positions)
    location isa Number || length(location) == n || error(
        "brm_coordinate_transport: completion `$(block.target)` has $n entries " *
        "but $(length(location)) location values")
    scale isa Number || length(scale) == n || error(
        "brm_coordinate_transport: completion `$(block.target)` has $n entries " *
        "but $(length(scale)) scale values")
    location, scale, scale .* ones(n)
end

# `log |det(d s / d z)|` of every standardized completion at RK coordinates `u`.
_brm_completions_logjacobian(t, u) = isempty(t.completions) ? 0.0 :
    let laws = t.completion_laws.read(u)
        sum(sum(log, _brm_completion_law(laws, block)[3]) for block in t.completions)
    end

# Stan's entries `s` of each standardized completion become RK's draws
# `z = (s - location) / scale`, at the location and scale of the point being
# built. A location or scale may read the values of another completion (a
# completed covariate in a later law), never of its own; the parts are solved
# again at the updated point until no draw changes, at most once per part
# beyond the first pass.
function _brm_completions_to_rk!(out, t, y)
    isempty(t.completions) && return out
    for _ in 0:length(t.completions)
        laws = t.completion_laws.read(out)
        settled = true
        for block in t.completions
            location, _, scale = _brm_completion_law(laws, block)
            z = (y[block.stan_positions] .- location) ./ scale
            settled &= isequal(z, out[block.rk_positions])
            out[block.rk_positions] = z
        end
        settled && return out
    end
    error("brm_stan_point_to_rk: the locations and scales of the standardized " *
        "completions $(Tuple(b.target for b in t.completions)) read one another's " *
        "draws in a cycle; the point has no unique RK draws")
end

# `move(t, u)` over the columns of a matrix of draws, coordinates × draws.
function _brm_move_draws(move, t, U::AbstractMatrix, n::Int)
    size(U, 1) == n || error(
        "$move: got a matrix of $(size(U, 1)) rows for $n coordinates; " *
        "a matrix holds one draw per column (coordinates × draws)")
    out = Matrix{eltype(U)}(undef, size(U))
    for (k, u) in enumerate(eachcol(U))
        out[:, k] = move(t, collect(u))
    end
    out
end

"""
    brm_rk_point_to_stan(t::BRMCoordinateTransport, u_rk) -> Vector
    brm_stan_point_to_rk(t::BRMCoordinateTransport, u_stan) -> Vector
    brm_rk_point_to_stan(t::BRMCoordinateTransport, U_rk::AbstractMatrix) -> Matrix
    brm_stan_point_to_rk(t::BRMCoordinateTransport, U_stan::AbstractMatrix) -> Matrix

Move an unconstrained POINT between the RK and Stan coordinate frames. Paired
coordinates, a simplex's included, move by `t.permutation`; each `t.centered`
block's standardized draws
`z` become the effects `b = diag(tau) * L * z` per level, or back, with the
point's own scales `tau` and correlation factor `L`; each `t.completions`
part's standardized draws `z` become Stan's entries
`s = location .+ scale .* z`, or back, with the location and scale RK
computes at that point; each `t.fields` field's draws become Stan's field
through its separation's linear map, or back through its inverse. The two
functions are inverses and both describe the same physical parameter point. They equal [`brm_rk_to_stan`](@ref) /
[`brm_stan_to_rk`](@ref) for a transport without centered, completion or
separated-field blocks. Neither mutates its input. Use
[`brm_stan_gradient_to_rk`](@ref) for gradients and
[`brm_stan_logdensity_to_rk`](@ref) for log densities.

A matrix holds one draw per column (coordinates × draws) and is moved column by
column: column `k` of the result is the moved column `k`. A matrix without
columns gives a matrix without columns.
"""
function brm_rk_point_to_stan(t::BRMCoordinateTransport, u::AbstractVector)
    out = _brm_rk_order_to_stan(t, u)
    for block in t.centered
        out[block.stan_positions] =
            first(_brm_centered_factor(block, u)) * u[block.rk_positions] .*
            transpose(_brm_centered_level_scales(block, u))
    end
    for block in t.fields
        out[block.stan_positions] = _brm_car_field_values(block, _brm_car_field_split(block, u)...)
    end
    isempty(t.completions) && return out
    laws = t.completion_laws.read(u)
    for block in t.completions
        location, _, scale = _brm_completion_law(laws, block)
        out[block.stan_positions] = location .+ scale .* u[block.rk_positions]
    end
    out
end

brm_rk_point_to_stan(t::BRMCoordinateTransport, U::AbstractMatrix) =
    _brm_move_draws(brm_rk_point_to_stan, t, U, length(t.rk_names))

function brm_stan_point_to_rk(t::BRMCoordinateTransport, y::AbstractVector)
    out = _brm_stan_order_to_rk(t, y)
    # A block's scales, correlation factor and mixing weights are already in
    # RK order.
    for block in t.centered
        out[block.rk_positions] = LowerTriangular(first(_brm_centered_factor(block, out))) \
            (y[block.stan_positions] ./ transpose(_brm_centered_level_scales(block, out)))
    end
    for block in t.fields
        out[block.rk_positions] = vcat(_brm_car_field_draws(block, y[block.stan_positions])...)
    end
    _brm_completions_to_rk!(out, t, y)
end

brm_stan_point_to_rk(t::BRMCoordinateTransport, Y::AbstractMatrix) =
    _brm_move_draws(brm_stan_point_to_rk, t, Y, length(t.stan_names))

"""
    brm_stan_gradient_to_rk(t::BRMCoordinateTransport, u_rk, stan_gradient) -> Vector

Pull back the gradient of Stan's normalized log density with Jacobian
(`propto=false, jacobian=true`), taken at `brm_rk_point_to_stan(t, u_rk)`, to
RK's coordinates at `u_rk`; the result is RK's log-density gradient. Paired
coordinates, a simplex's included, move by `t.permutation`. A centered
block multiplies by the transpose of the Jacobian of `z -> b`, which also
moves its scale and correlation coordinates, and adds the gradient of that
map's log-Jacobian (see [`brm_stan_logdensity_to_rk`](@ref)). A standardized
completion's entries `s = location .+ scale .* z` pull back to `scale .* g` on
its draws and, through the location and scale, to every coordinate they read
(a reverse-mode Enzyme pullback of RK's values, which needs Enzyme loaded),
plus the gradient of the log-Jacobian `sum(log, scale)`. A separated
`car(...)` field multiplies by the transpose of its linear map, whose
log-Jacobian is in the constant `t.logdensity_offset`. Neither input is
mutated.
"""
function brm_stan_gradient_to_rk(t::BRMCoordinateTransport, u::AbstractVector,
        g::AbstractVector)
    length(u) == length(t.rk_names) || error(
        "brm_stan_gradient_to_rk: got $(length(u)) point values for " *
        "$(length(t.rk_names)) RK coordinates")
    out = _brm_stan_order_to_rk(t, g)
    for block in t.centered
        _brm_centered_pullback!(out, block, u, g)
    end
    for block in t.fields
        out[block.rk_positions] = _brm_car_field_pullback(block, g[block.stan_positions])
    end
    _brm_completions_pullback!(out, t, u, g)
end

# Adds the standardized completions' pullback to `out`, the permuted Stan
# gradient `g` with the other blocks' pullbacks: `scale .* g` on each part's
# draws, and the cotangents `g` of its location and `g .* z .+ 1 ./ scale`
# of its scale (the second term the log-Jacobian's gradient), summed for a
# scalar location or scale, pulled back to every RK coordinate at once.
function _brm_completions_pullback!(out, t, u, g)
    isempty(t.completions) && return out
    laws = t.completion_laws.read(u)
    cotangents = Dict{Symbol,Any}()
    for block in t.completions
        location, scale, entries = _brm_completion_law(laws, block)
        gs = g[block.stan_positions]
        z = u[block.rk_positions]
        out[block.rk_positions] = entries .* gs
        cotangents[block.location] = location isa Number ? sum(gs) : gs
        cs = gs .* z .+ 1 ./ entries
        cotangents[block.scale] = scale isa Number ? sum(cs) : cs
    end
    out .+= _brm_completion_pullback(t.completion_laws, Vector{Float64}(u), cotangents)
end

"""
    brm_stan_logdensity_to_rk(t::BRMCoordinateTransport, u_rk, stan_value) -> Real

RK's log density at `u_rk`, from Stan's normalized log density with Jacobian
(`propto=false, jacobian=true`) `stan_value` at
`brm_rk_point_to_stan(t, u_rk)`: `stan_value + t.logdensity_offset` (the
constant offset of separated `car(...)` fields) plus, for each centered block, the log-Jacobian
`G * log(det(diag(tau) * L))` of its map `z -> b` over its `G` levels at
`u_rk` (plus `K/2 * sum(log, w)` over a Student-t block's mixing weights), and,
for each standardized completion, the log-Jacobian `sum(log, scale)` of its
map `z -> location .+ scale .* z` over its entries at `u_rk`. Works for every
transport; without centered blocks or standardized completions it equals
`stan_value + t.logdensity_offset`.
"""
function brm_stan_logdensity_to_rk(t::BRMCoordinateTransport, u::AbstractVector,
        stan_value::Real)
    length(u) == length(t.rk_names) || error(
        "brm_stan_logdensity_to_rk: got $(length(u)) point values for " *
        "$(length(t.rk_names)) RK coordinates")
    stan_value + getfield(t, :logdensity_offset) +
        sum((_brm_centered_logjacobian(block, u) for block in t.centered); init=0.0) +
        _brm_completions_logjacobian(t, u)
end

# The Stan constrained name of entry `(i, j)` of a paired correlation factor;
# one stratum's factor of a stratified block sits at `stan_index` of its
# carrier's array.
_brm_stan_factor_name(factor, i, j) =
    join((factor.stan_carrier, get(factor, :stan_index, ())..., i, j), ".")

_brm_physical(::Val{:identity}, stan_value) = stan_value
_brm_physical(::Val{:exp}, stan_value) = exp(stan_value)

# The emitter records a declaration's complete scope path. Constrained values
# expose statistical submodels as nested named tuples, while older declarations
# remain top-level properties.
function _brm_rk_declaration_value(values, declaration::Symbol)
    hasproperty(values, declaration) && return getproperty(values, declaration)
    for field in split(String(declaration), '.')
        values = getproperty(values, Symbol(field))
    end
    values
end


# Multiresolution sampler coordinates identify shared spatial innovations,
# channel labels, and the times retained by that innovation's readers.
function _brm_transport_pairs!(pairs, correlations, simplexes, centered,
        ::Val{:gmrf_multiresolution}, record, rk, d, stan, stan_pos)
    (; entry, base, state) = _brm_transport_gmrf_term(record, d, :gmrf_multiresolution)
    f, columns = record.fit, rk.plan.columns
    native = brm_gmrf_multiresolution_support(columns[f.east], columns[f.north],
        columns[f.time], columns[f.channel], record.multiresolution).geometry
    g = state.support
    record.multiresolution == state.multiresolution && native.times == g.times &&
        native.spatial.conditionals.east == g.spatial.conditionals.east &&
        native.spatial.conditionals.north == g.spatial.conditionals.north &&
        native.spatial.basis_ptr == g.spatial.basis_ptr &&
        native.spatial.basis_node == g.spatial.basis_node &&
        native.paths.state_ptr == g.paths.state_ptr && native.paths.state_time == g.paths.state_time &&
        Set(record.state_axes.channels) == Set(state.channels) ||
        _brm_transport_error(:parameterization_mismatch,
            "brm_coordinate_transport: GMRF $(base) has different shared OU coordinates")
    C = length(state.channels)
    channel_index = Dict(c => i for (i, c) in enumerate(state.channels))
    _brm_transport_gmrf_pairs!(pairs, record, d, stan, entry, base, g.ncoordinates) do j
        coordinate = _brm_multiresolution_coordinate(native, record.state_axes.channels, j)
        coordinate, channel_index[coordinate.channel] + C * ((j - 1) ÷ C)
    end
end
