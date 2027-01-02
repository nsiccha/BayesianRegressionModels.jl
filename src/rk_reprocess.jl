# src/rk_reprocess.jl — frozen replay of a fitted RKBRMI on new data.
#
# RK preprocessing is in-graph: the emitted program computes standardization
# anchors, basis fits and level positions from its bound inputs. A replay binds
# new data to the SAME program, with the fitted values frozen at the training
# data's (user principle 077lr1b: preprocessing in-graph, frozen by partial
# evaluation):
#
# - every in-graph anchor reads a fit-role input (`_rk_fit_twin!`): the same
#   array at fit time, the training column at replay, so RKPPL's bind-time
#   evaluation computes the training anchors while the per-row transform reads
#   the new rows;
# - planning the new data runs under `_BRMFrozenReplay`, so every Julia-side
#   fit (level sets, the planner's own value checks) and every
#   `name = constant(expr)` takes its training value.
#
# The replay's emitted program must equal the fit's, statement for statement:
# anything a fit site still derived from the new data would show up as a
# different literal, and is refused rather than evaluated. A numeric scalar a
# sampled parameter's law reads by name has no literal to differ, so its value
# must equal the fit's too (`_rk_check_replay_priors`).
#
# A design may omit responses (prediction). Each omitted response plans as a
# `_BRMAbsentResponse`: the fit's route, no values. It is never bound, and
# RKPPL binds its observation without a value (rkppl-use §14), so values that
# do not read it evaluate and the density is refused, naming it.

"""
    BRMReplayError <: Exception

Why an `RKBRMI` replay — opening a stored [`BRMFittedState`](@ref) with
`RKBRMI(builder(design), state)` or calling [`reprocess`](@ref) on a fitted
backend — refused to freeze the fit's preprocessing.

Consumers such as web apps can inspect the fields without parsing `message`:

- `reason::Symbol`:
  - `:version_mismatch`: the stored state is from an incompatible
    `BayesianRegressionModels` version or format (unsupported state format,
    missing component prior input, unconvertible older smooth-term state,
    missing older-state metadata, coordinates stored in an earlier statement
    order, or an emitted-code mismatch whose recorded `state_version` differs
    from `current_version`). Export the state again from the fit (or refit if
    `CHANGELOG.md` requires it).
  - `:data_mismatch`: the new data changed the fitted RK program, a prior or
    generated input, or the coordinates (including live `reprocess` refusals,
    value-only changes in checked `prior input:` / `input:` /
    `component prior input:` lines, and emitted-code changes when
    `state_version == current_version`). Correct the design data, or rebuild
    with `freeze_constants=false` / `resample_groups`.
  - `:program_mismatch`: emitted program code differs from a stored state that
    carries no recorded exporting version (`state_version === nothing`,
    exported before version recording), so either another
    `BayesianRegressionModels` version emitted the model differently or the new
    data changed the program.
  - `:model_mismatch`: the stored state was exported from a different model
    declaration.
- `summary::String`: one short plain sentence without model or program text,
  suitable for showing to a reader.
- `fitted::Union{Nothing,String}` and `replay::Union{Nothing,String}`: the
  first differing fitted and replayed statement, input, or declaration (or
  `nothing` when the refusal is not a pairwise diff).
- `detail::String`: full technical difference or diagnostic block for logs
  (empty when none).
- `current_version::Union{Nothing,VersionNumber}`: the running
  `pkgversion(BayesianRegressionModels)`.
- `state_version::Union{Nothing,VersionNumber}`: the
  `BayesianRegressionModels` version that exported the `BRMFittedState`, or
  `nothing` for live `reprocess` and states exported before version recording.
- `message::String`: the complete REPL diagnostic printed by `Base.showerror`.
"""
struct BRMReplayError <: Exception
    reason::Symbol
    summary::String
    fitted::Union{Nothing,String}
    replay::Union{Nothing,String}
    detail::String
    current_version::Union{Nothing,VersionNumber}
    state_version::Union{Nothing,VersionNumber}
    message::String
end

Base.showerror(io::IO, err::BRMReplayError) = print(io, err.message)

_brm_replay_error(reason::Symbol, summary::AbstractString, message::AbstractString;
        fitted::Union{Nothing,AbstractString}=nothing,
        replay::Union{Nothing,AbstractString}=nothing,
        detail::AbstractString="",
        state_version::Union{Nothing,VersionNumber}=nothing) =
    throw(BRMReplayError(reason, String(summary),
        fitted === nothing ? nothing : String(fitted),
        replay === nothing ? nothing : String(replay),
        String(detail), pkgversion(@__MODULE__), state_version, String(message)))

const _RK_PROGRAM_INPUT_PREFIXES = ("input: ", "component prior input: ", "prior input: ")
_rk_is_program_input_line(line::AbstractString) =
    any(prefix -> startswith(line, prefix), _RK_PROGRAM_INPUT_PREFIXES)
_rk_program_input_key(line::AbstractString) = first(split(line, " = "; limit=2))

"""
    reprocess(rk::RKBRMI, new_data; freeze_constants=true, resample_groups=()) -> RKBRMI

Bind `new_data` to the fitted RK model `rk` with the TRAINING fit's
preprocessing and its translated program. The replay reuses the fit's
executable graph (`rk.model`) when the design generates the program that graph
was built from, whatever its row counts, and otherwise builds one graph of its
own, with the same coordinates, as for a column of another element type. The
returned backend evaluates the same draws on the new rows: densities through
[`rk_logdensity_problem`](@ref), authored values through
`ReactiveKernels.prepare(rk2.model.spec; have, want, bound=rk_bound_data(rk2))`,
and RKPPL's queries over a binding, posterior-predictive draws included,
through [`rk_bound_plan`](@ref).

- `freeze_constants=true` (default; prediction and replay): `center` /
  `zscale` / `standardize` anchors, completed-covariate anchors, factor,
  `mo` and group level sets, spline fits, HSGP intervals and length-scale
  floors, R2D2 variances and `name = constant(expr)` values are the training
  fit's. A one-row design is fine. An unseen factor, `mo` or group level is
  an error. A `cdar(step; by = g)` or `rw(t)` walk keeps its fitted grid and
  its fitted path: each row reads the walk at its own step (and group), so
  the design may repeat, reorder or leave out grid cells, and its responses
  may change (cumulative updates on a fixed calendar). A step or level the fit
  did not have is an error; a forecast past the last fitted step is
  SBBRMI-only so far, as is `resample_groups` over a walk's `by`. An exact
  `gp(...)`, an `ar(...)` or `dar(...)` path, an `me(...)` term and a
  structured group field hold the training rows' latent values by row
  position, so they are refused (`freeze_constants=false` rebuilds).
  So do the sampled missing entries of an `mi(x)` covariate: `x` must be
  missing in the fit's rows (and groups, with group totals), or its missing
  entries are drawn for the new rows with `resample_covariates`, below.
- `freeze_constants=false`: fresh-fit semantics, equivalent to rebuilding on
  `new_data` (`RKBRMI` of the rebound model); its coordinates need not match
  `rk`'s.
- `resample_groups=[:g]`: group `g` takes its levels from `new_data` (new
  subjects). A factor slope on that column, such as `(1 + factor(g) | a)`,
  still requires levels from the fit. The replay is a model of its own
  rows: its coordinates hold the new levels' standardized draws in place of the
  fit's (a `(… | g)` block's, and a grouped `hsgp(x; by = g)` term's basis
  weights and per-level hyper effects), so a draw of the fit does not apply to
  its density or queries. To evaluate a draw of the fit with the new levels'
  values in `have` (`have=(:unconstrained, :b_p_g, ports...)`), bind the design
  with [`rk_design_binder`](@ref)`(rk; resample_groups)`, whose inputs keep the
  fit's level set; `binder.level_inputs` names those values.
  Record fields use their authored names: `:site` selects `setting.site` in
  each member, including margins joined through `parentblock`. Member-own
  group effects and grouped HSGPs follow the same selection. A partial
  selection of a joined block requires `freeze_constants=true` to retain the
  other margins. To draw those effects for a fitted draw, pass the binder
  to [`rk_new_population_effects`](@ref). It asks RKPPL to generate the
  selected effects at the fitted hyperparameters.
- `resample_covariates=[:x], keep_observed=true`: forecast new rows of a fit
  with an `mi(x)` covariate. The design's observed `x` values are used as
  given; its missing entries are coordinates of the replay, in place of the
  fit's training gaps, and every other coordinate is the fit's.
  [`transport_draws`](@ref)`(rk, replay, draws; resample_covariates=[:x])`
  maps the fit's posterior draws onto the replay, drawing the design's
  missing entries from their law. It needs a non-centered `Normal` or
  `LogNormal` completion without group totals (`RKBRMI(model;
  completions=[:x])`), whose missing entries are standard normal draws of
  that law. Its coordinates are its own, so the replay builds its own kernel
  (one compilation) rather than sharing `rk.model`. `keep_observed=false`
  (drawing every row of `x`) is SBBRMI's population prediction and is
  refused here.

`new_data` supplies every data column the model reads. With
`freeze_constants=true` it may omit numeric scalar inputs (their fitted values
are kept) and responses. Omitted responses, including scalar outcomes, are bound without values,
so authored values (`want=(:mu,)`, `@plate` cell outputs) evaluate on the new
rows, while the density and other queries that read an omitted response are
refused, naming it. Bounded likelihoods (`censored`, `truncated`,
`interval_censored`) plan without their response; their bound columns stay
required. A model whose planning reads the response values (for example an
`mi(y)` response, or an `Ordinal`, `CategoricalLogit` or `Categorical`
response, whose levels the graph codes) needs them.

A supplied numeric scalar a prior reads must equal the fitted value, or the
replay is refused: a design cannot change a fitted prior. That covers every
sampled parameter's law, a `@plate` cell latent's included, and a scalar it
reads through an assignment. A scalar only a `@plate` cell's values or
observations read (a dose, a known observation scale) is a design input, and
takes the design's value.
"""
Base.@nospecializeinfer function reprocess(@nospecialize(rk::RKBRMI), @nospecialize(new_data);
        freeze_constants::Bool=true, @nospecialize(resample_groups=()),
        @nospecialize(resample_covariates=()), keep_observed::Bool=false, kwargs...)
    _rk_check_keywords(kwargs)
    # The design binder's replay reads the design itself: it finds each input's
    # column by identity (`_rk_design_column_of`) and keeps no replay.
    new_data = _brm_owned_data(new_data)
    _rk_reprocess(rk, new_data; freeze_constants, resample_groups, resample_covariates,
        keep_observed, own_kernel=true)
end

# `own_kernel=false` is the design binder's replay: it cuts the fit's graph and
# never reads a replay's own, so a replay that needs another program keeps
# sharing that graph instead of building its own (`_rk_fit_graph_serves`).
Base.@nospecializeinfer function _rk_reprocess(@nospecialize(rk::RKBRMI), @nospecialize(new_data);
        freeze_constants::Bool, @nospecialize(resample_groups),
        @nospecialize(resample_covariates), keep_observed::Bool, own_kernel::Bool,
        bridged::Bool=false)
    prefix = "RK reprocess"
    covariates = _rk_forecast_covariates(rk.plan, resample_covariates, keep_observed; prefix)
    isempty(covariates) || freeze_constants || throw(ArgumentError("$prefix: " *
        "`resample_covariates` forecasts with the fit's frozen constants; " *
        "`freeze_constants=false` rebuilds the model instead"))
    isempty(covariates) || rk.fitted === nothing || throw(ArgumentError("$prefix: " *
        "`resample_covariates` needs the fit's data-bound backend; a data-free " *
        "replay of a fitted state does not forecast `mi()` covariates yet"))
    car_units = _rk_fitted_car_units(rk.plan)
    if !freeze_constants
        rk.fitted === nothing || _rk_check_saved_responses(rk.fitted.state, new_data, prefix)
        _rk_refuse_partial_joint_resample(parent(rk),
            _rk_resample_group_set(brm_source(rk), resample_groups; prefix,
                state=_rk_fitted_state(rk)); prefix)
        axes = _brm_collection_axes(brm_source(rk))
        # Like a builder, bind the constants before handing the model to
        # RKBRMI. The source and its parent share those values.
        rebound = isempty(axes) ?
            _brm_evaluate_constants(_brm_rebind_brmi(parent(rk), new_data)) :
            first(axes).builder(new_data)
        return RKBRMI(rebound; completions=_rk_completion_mode(rk.plan),
            car_units=_rk_rebuilt_car_units(car_units))
    end
    new_data = _brm_collection_replay_data(brm_source(rk), new_data)
    _rk_frozen_reprocess(rk, new_data; resample_groups, covariates, car_units, prefix,
        own_kernel, bridged)
end

# The next target of an SMC bridge. The bridge weighs each draw by this model's own
# density, so unlike a prediction from the draws it may have its missing entries in
# other rows, as when cumulative data are sorted by unit. Like `reprocess`, it
# copies the columns it reads.
Base.@nospecializeinfer _rk_bridge_replay(@nospecialize(rk::RKBRMI), @nospecialize(new_data)) =
    _rk_reprocess(rk, _brm_owned_data(new_data); freeze_constants=true, resample_groups=(),
        resample_covariates=(), keep_observed=false, own_kernel=true, bridged=true)

# Once per design. Neither this nor the helpers below specialize on the fit or
# its model, whose types spell the model's columns, so a process compiles them
# once for every model (snag `brm-methods-spec-39436695`).
Base.@nospecializeinfer function _rk_frozen_reprocess(@nospecialize(rk::RKBRMI), @nospecialize(new_data);
        @nospecialize(resample_groups), @nospecialize(covariates),
        @nospecialize(car_units), prefix, own_kernel::Bool=true, bridged::Bool=false)
    groups = _rk_resample_group_set(brm_source(rk), resample_groups; prefix,
        state=_rk_fitted_state(rk))
    _rk_refuse_level_correlated_resample(parent(rk), groups; prefix)
    _rk_refuse_grouped_hsgp_resample(parent(rk), groups; prefix)
    if !isempty(_brm_collection_axes(brm_source(rk)))
        fitted = rk.fitted === nothing ? rk_bound_data(rk) : _rk_fitted_state(rk).fitted.values
        _rk_check_member_replay_groups(brm_source(rk), _rk_coordinate_records(rk),
            fitted, new_data, groups; prefix)
    end
    # A data-free backend (`RKBRMI(brmi, state)`) replays from its fitted state.
    rk.fitted === nothing || return _rk_fitted_replay_of(brm_source(rk), new_data,
        _rk_fitted_state(rk), resample_groups, rk, prefix, bridged ? :bridged : :fixed)
    training = _rk_frozen_training(parent(rk))
    unknown = setdiff(groups, keys(training))
    isempty(unknown) || error(
        "$prefix: `resample_groups` names $(sort!(collect(unknown))), which " *
        "is not a data column of the fitted model")
    # Scalar defaults must never fill a response omitted from the design.
    # Use loops here so a closure over `new_data` need not compile per model.
    absent = _rk_omitted_scalars(_rk_replay_scalars(rk), new_data)
    for name in _rk_observed_names(rk.plan)
        haskey(training, name) && !_brm_df_has_column(new_data, name) &&
            (absent[name] = _BRMAbsentResponse{eltype(training[name])}(name))
    end
    # A response the fit left unobserved stays unobserved on its replays, so a
    # design's measured values of it never change what the fit's draws mean.
    for (name, column) in rk.plan.columns
        _rk_omitted_column(column) && (absent[name] = column)
    end
    # The completed model of `rk_generated_replay` conditions on a response its
    # fit left unobserved without holding values for it: they are the batch's.
    # It stays without values on its replays for the same reason, so a design's
    # measured values of it do not change the cell the program states.
    for (name, column) in training
        column isa _BRMAbsentResponse && (absent[name] = column)
    end
    merge!(absent, _rk_car_fitted_edges(parent(rk), new_data, training))
    data = _BRMReplayData(new_data, absent)
    rebound = _brm_rebind_brmi(parent(rk), data)
    _, fitted = _brm_resolve_constants(parent(rk); prefix)
    constants = Dict{Symbol,Any}(c.name => c.value for c in fitted)
    frozen = _BRMFrozenReplay(training, groups)
    plan = _brm_with_frozen_replay(_RKFrozenPlanning(rebound, constants,
        (_rk_completion_request(rk.plan), car_units), _rk_regression(rk.plan).inactive),
        frozen)
    replay_rows = _RKReplayRows(rebound, constants, frozen)
    retained = _rk_retained_program(rk)
    # This emission's coordinate inventory is the replay's, so preparing the
    # replay (its start, its preparation point) emits nothing again.
    replayed, records = _rk_emit_with_records(plan)
    _rk_check_replay_program(_rk_replay_statements(retained, rk.plan),
        _rk_replay_statements(replayed, plan); prefix)
    _rk_check_replay_priors(replayed, plan, _rk_scalar_data(parent(rk)), new_data; prefix)
    _rk_check_replay_terms(plan, groups; prefix)
    bridged || _rk_check_completion_rows(plan, _rk_completion_rows(rk.plan), covariates,
        _rk_layout_coordinate_names(rk); prefix)
    _rk_check_replay_groupings(plan, groups; prefix)
    # The fit's program, translated once, binds the replay's data too, unless
    # a callable differs under the same name.
    program = _rk_same_callables(retained, replayed) ? rk.program : _RKOnce()
    compatible = isempty(groups) && isempty(covariates) &&
        (!bridged || _rk_completion_rows(plan) == _rk_completion_rows(rk.plan))
    generated_design = if compatible
        fit = isnothing(rk.generated_design) ? rk : rk.generated_design.fit
        (; fit, data=_brm_sealed_data(new_data))
    end
    replay = _rk_seed_coordinate_records!(RKBRMI(parent(rk), plan, rk.model; program,
        source=brm_source(rk), model_plan=rk.model_plan, generated_design, replay_rows,
        keep=rk.keep,
        draw_binding=compatible ? rk.prepared.draw_binding : Ref(nothing)), records)
    # Same coordinates, so the fit's draws mean the same thing on the replay.
    # Resampled groups size their effects by the new data's levels; a
    # forecast covariate's missing entries are the design's.
    if isempty(groups)
        fitted_names = _rk_without_covariate_coordinates(
            _rk_layout_coordinate_names(rk), covariates)
        replay_names = _rk_without_covariate_coordinates(
            _rk_bound_coordinate_names(replay), covariates)
        fitted_names == replay_names || _rk_refuse_replay_coordinates(plan,
            fitted_names, replay_names; prefix)
    end
    if isempty(covariates)
        own_kernel && !_rk_fit_graph_serves(rk, replay) || return replay
        # The fit's graph refuses a design that generates another program, such
        # as one whose array inputs have other element types or ranks (an
        # `mm(...)` member column that holds `missing` for absent members; snag
        # `rkppl-fitted-gra-9f428b0c`). Row counts alone do not change the
        # program from RKPPL 0.2.127 (snag `prepare-the-firs-2a9a383d`).
        # Build the kernel for this binding, sharing the fit's translated
        # program. Its coordinates are the ones checked above, so the fit's
        # draws keep their meaning where they did.
        return _rk_seed_coordinate_records!(RKBRMI(parent(rk), plan,
            _rk_rebuild_model(replay); program=replay.program, bound=replay.bound,
            source=brm_source(rk), model_plan=plan, generated_design, replay_rows,
            keep=rk.keep,
            draw_binding=compatible ? rk.prepared.draw_binding : Ref(nothing)), records)
    end
    # A forecast replay's coordinates are its own (the design's missing
    # entries in place of the fit's), and a reused build describes its
    # original binding only: build the kernel for this binding, sharing the
    # fit's translated program.
    _rk_seed_coordinate_records!(RKBRMI(parent(rk), plan, _rk_rebuild_model(replay);
        program=replay.program, bound=replay.bound, source=brm_source(rk),
        model_plan=plan, replay_rows, keep=rk.keep), records)
end

"""
    rk_prior_draws(rk::RKBRMI, n; seed)

Draw `n` joint realizations of a prior-only model: `rk` built with its
response columns omitted, so that no likelihood term reaches a declaration and
the sampler has zero coordinates. Each draw runs the model's declarations in
dependency order. It is `rk_generated_draws` at the empty point: the batch
holds every parameter an omitted response reads, including the group effects.

Pass the batch to `rk_draw_values(reprocess(rk, design), draws, names)` to
evaluate the same realizations on each design. Frozen replay uses the
training levels, coefficient order and preprocessing. A law used for a
prior draw must supply a normalized generator. A model that still samples a
declaration (a restriction whose mass moves with a sampled value, a measured
covariate's latent values, a bound observation) is refused.
"""
function rk_prior_draws(rk::RKBRMI, n::Integer; seed::Integer)
    n > 0 || throw(ArgumentError("rk_prior_draws requires a positive draw count"))
    sampled = sort!(unique!(Symbol[_rk_record_root(name) for name in _rk_layout_coordinate_names(rk)]))
    isempty(sampled) || throw(ArgumentError(
        "RK prior draws require a fully generative prior. The model keeps sampled parameters: " *
        join(sampled, ", ") * "."))
    rk_generated_draws(rk, Matrix{Float64}(undef, 0, n); seed)
end

# `points` holds the packed draws for rk_generated_replay. The batch also
# retains sites that the target still generates and, when needed, the fit's
# draws and streams for evaluating assignments of omitted responses.
struct _RKGeneratedBatch
    points::Matrix{Float64}
    binding::Base.RefValue{Nothing}
    coordinates::Vector{Symbol}
    generated::Vector{Any}
    readouts::Union{Nothing,NamedTuple}
end
Base.length(draws::_RKGeneratedBatch) = size(draws.points, 2)

"""
    rk_generated_draws(rk::RKBRMI, U; seed)

Draw the parameters needed to predict omitted responses or read unobserved
keyed components, conditional on each fitted posterior column of `U`. The
batch retains the fitted population coefficients and subject effects. Shared
Gaussian group-effect blocks draw their missing margins conditional on the
fitted correlation and effects. Each skipped law needs a normalized generator.
Pass the resulting batch to `rk_draw_values` on the fit or a compatible frozen
`reprocess` design to reuse the same physical member parameters across fields
and schedules. Assignments of an omitted response share its draw. On a
new design, RKPPL draws the response on a separate reproducible stream
using the same parameters, ignoring supplied values of that response.
Use [`rk_generated_replay`](@ref) for the target backend and
its packed coordinates. Supply the same integer seed to reproduce the batch.
If a generated quantity fails at draw time, the `ArgumentError` names the
quantity and includes the original message. This also applies to
[`rk_prior_draws`](@ref).
"""
function rk_generated_draws(rk::RKBRMI, U::AbstractMatrix; seed::Integer)
    U = _brm_cut_draws(U, _rk_layout_coordinate_names(rk); prefix="rk_generated_draws")
    readout = _rk_generated_readout(rk)
    rng = Random.Xoshiro(seed)
    points, generated, readouts = _rk_generate_replay_points(readout, U, rng)
    _RKGeneratedBatch(points, rk.prepared.draw_binding, readout.coordinates, generated, readouts)
end
# Generated values at each packed draw (ReactiveKernels package extension).
function _rk_generated_values end
function _rk_response_readouts end
function _rk_generate_replay_points end

function _rk_generated_readout(rk)
    _rk_once!(rk.prepared.readout) do
        design = rk.generated_design
        isnothing(design) && return _rk_ordinary_readout(rk)
        original = _rk_generated_readout(design.fit)
        backend = reprocess(original.backend, design.data)
        merge(original, (; backend, coordinates=_rk_bound_coordinate_names(backend),
            design=(; original.backend, design.data), kept=_RKOnce()))
    end
end

function _rk_ordinary_readout(rk)
    rk.model_plan === rk.plan || throw(ArgumentError(
        "rk_generated_draws: generate the batch on the training fit before resampling " *
        "levels or forecasting covariates on a new design"))
    brmi = parent(rk)
    # A saved fit's new design can supply a response the fit omitted,
    # or lack one it observed. Only the former needs a completed target.
    missing = Dict{Symbol,Any}()
    for column in values(rk.plan.columns)
        _rk_omitted_column(column) || continue
        missing[column.name] = _BRMAbsentResponse{eltype(column)}(column.name)
    end
    backend = if isempty(missing)
        rk
    else
        isnothing(rk.fitted) || throw(ArgumentError(
            "rk_generated_draws: completing an omitted response needs the data-bound fit " *
            "to prepare that response's predictors on the training design"))
        source = _brm_rebind_brmi(brmi, _RKResponseSubstitution(missing))
        # Conditioning the omitted responses can turn generated entries into
        # fitted ones. Keep their original coordinates for the draw transfer.
        _rk_build_backend(source; completions=_rk_completion_request(rk.plan),
            car_units=_rk_fitted_car_units(rk.plan))
    end
    # `kept` is the backend of `rk_generated_replay`, built when a replay asks for it.
    (; fit=rk, target=backend, backend, coordinates=_rk_layout_coordinate_names(backend),
        generator=_RKOnce(), design=nothing, kept=_RKOnce())
end

# `rk` with each shared block stated over all its margins. A fit states the
# margins it fits apart from the others (`_rk_block_remaining`). A replay that
# holds both states them as one block, as the model with every response
# observed does, so a new level's effects are one row of it.
Base.@nospecializeinfer function _rk_joined_backend(@nospecialize(rk::RKBRMI))
    any(r -> r.kind === :ranef_completion, _rk_stated_records(rk)) || return rk
    rk.fitted === nothing || return _rk_joined_fitted(rk)
    _rk_build_backend(parent(rk); completions=_rk_completion_request(rk.plan),
        car_units=_rk_fitted_car_units(rk.plan), inactive=())
end

# The kernel of a backend's own binding (ReactiveKernels package extension).
function _rk_rebuild_model end
# `RKBRMI(source; …)` under a given activity decision (`inactive`), or with the
# one RKPPL's roles of a first lowering give (`nothing`).
function _rk_build_backend end

# Whether `fit`'s graph evaluates `replay`'s binding: the binding generates the
# program that graph was built from. RKPPL decides (rkppl-use §14, "Rebinding").
# Differing input types answer without generating a program.
Base.@nospecializeinfer _rk_fit_graph_serves(@nospecialize(fit::RKBRMI), @nospecialize(replay::RKBRMI)) =
    _rk_same_input_types(fit, replay) && _rk_generates_program(replay, fit.model)
# Whether a backend's binding generates the program `model` was built from
# (ReactiveKernels package extension).
function _rk_generates_program end

# Whether every array input `replay` binds has the element type and rank it
# has in `fit`'s binding: RKPPL declares a data input by those two (and a
# scalar by its type). Scalars are not compared: an omitted scalar binds as
# RKPPL's absent value, which the fit's declaration admits, and RKPPL still
# refuses a scalar of another type when it is read.
Base.@nospecializeinfer function _rk_same_input_types(@nospecialize(fit::RKBRMI),
        @nospecialize(replay::RKBRMI))
    fitted = rk_bound_data(fit)
    for (name, value) in pairs(rk_bound_data(replay))
        haskey(fitted, name) || continue
        _rk_array_input_type(value) == _rk_array_input_type(fitted[name]) || return false
    end
    true
end
_rk_array_input_type(::AbstractArray{T,N}) where {T,N} = AbstractArray{T,N}
_rk_array_input_type(_) = nothing

# The `mi()` covariates a forecast replay takes the design's missing entries of
# (`resample_covariates` with `keep_observed=true`). Each must be a
# non-centered location-scale completion without group totals: its missing
# entries are standard normal draws of its law (`_rk_emit_standardized!`), so
# `transport_draws` draws them exactly, whatever the posterior draw.
function _rk_forecast_covariates(plan, resample_covariates, keep_observed; prefix)
    names = Set{Symbol}()
    for name in (resample_covariates isa Symbol ? (resample_covariates,) : resample_covariates)
        name isa Symbol || throw(ArgumentError("$prefix: `resample_covariates` names " *
            "`mi()` covariates as Symbols, got $(repr(name))"))
        push!(names, name)
    end
    if isempty(names)
        keep_observed && throw(ArgumentError("$prefix: `keep_observed=true` needs " *
            "`resample_covariates` naming the `mi()` covariates whose missing " *
            "entries the design draws"))
        return names
    end
    keep_observed || throw(ArgumentError("$prefix: RKBRMI's `resample_covariates` " *
        "keeps the design's observed values and draws only its missing entries: " *
        "pass `keep_observed=true`. Drawing every row of a covariate fresh is " *
        "SBBRMI's population prediction (`reprocess(sb, rows; resample_covariates=...)`)."))
    completions = Dict(c.source => c for c in _rk_value_completions(plan))
    for name in sort!(collect(names))
        c = get(completions, name, nothing)
        c === nothing && throw(ArgumentError("$prefix: `resample_covariates` names " *
            "`$name`, which is not an `mi()` covariate with sampled missing entries " *
            "in this model" * (isempty(completions) ? "" : "; those are " *
                join(("`$s`" for s in sort!(collect(keys(completions)))), ", "))))
        c.noncentered && c.totals === nothing && _rk_location_scale_law(c.distribution) ||
            throw(ArgumentError("$prefix: forecasting `mi($name)` on new rows draws " *
                "its missing entries as standard normal draws of its law, which " *
                "needs a non-centered `Normal` or `LogNormal` completion without " *
                "group totals: fit with `RKBRMI(model; completions=[:$name])`"))
    end
    names
end
_rk_value_completions(plan::_RKValuePlan) = plan.completions
_rk_value_completions(plan) = ()

# The rows each completion's missing entries stand for, by covariate: one entry
# per row, in the order the program reads them, and with group totals the end of
# each group among them (`ends`), which says whose share an entry is.
Base.@nospecializeinfer function _rk_completion_rows(@nospecialize(plan))
    rows = Dict{Symbol,NamedTuple{(:rows, :ends),Tuple{Vector{Int},Vector{Int}}}}()
    for c in _brm_statements(_rk_value_completions(plan))
        rows[c.source] = (; rows=collect(Int, plan.columns[c.missing_rows]),
            ends=c.totals === nothing ? Int[] : collect(Int, plan.columns[c.totals.ends]))
    end
    rows
end

# A missing entry the fit samples is a coordinate of its own row, and the
# program places the coordinates by position. A replay with as many missing
# entries in other rows would read the entry of one row as another's, so the
# rows must be the fit's (as on SBBRMI). Entries drawn for the design itself
# (`resample_covariates`), and entries the fit does not sample because no
# likelihood term reads them, are no coordinates of the fit. A `growing` window
# keeps the fitted rows and may add rows after them.
Base.@nospecializeinfer function _rk_check_completion_rows(@nospecialize(plan), fitted,
        @nospecialize(covariates), fitted_names; prefix, growing::Bool=false)
    replayed = _rk_completion_rows(plan)
    for source in sort!(collect(keys(replayed)))
        source in covariates && continue
        any(name -> _rk_record_root(name) === source, fitted_names) || continue
        fit = get(fitted, source, nothing)
        if fit === nothing
            @warn "$prefix: the fitted state was exported by an earlier BRM and does " *
                "not record in which rows `$source` was missing. The fit's draws hold one " *
                "value for each of those rows, so this replay is right only when " *
                "`$source` is missing in the same rows; export the state again to check it" maxlog=1
            continue
        end
        now = replayed[source]
        now == fit && continue
        growing && isempty(now.ends) && isempty(fit.ends) &&
            length(now.rows) >= length(fit.rows) &&
            now.rows[1:length(fit.rows)] == fit.rows && continue
        error("$prefix: `mi($source)` needs its missing entries in the fit's rows" *
            (now.rows == fit.rows ? ", in the fit's groups" : "") *
            ": the fit's draws hold one value for each of them, which belongs to its row. " *
            (now.rows == fit.rows ? "" : "`$source` is missing in $(_rk_rows_text(now.rows)), " *
                "and was missing in $(_rk_rows_text(fit.rows)) of the fit's data. ") *
            "To predict on other rows, draw their missing entries: " *
            "`reprocess(rk, new_data; resample_covariates=[:$source], keep_observed=true)` " *
            "on a fit with `completions=[:$source]`. " *
            "To fit them, rebuild with `freeze_constants=false`")
    end
end
_rk_rows_text(rows) = isempty(rows) ? "no row" :
    (length(rows) == 1 ? "row " : "rows ") * join(sort(rows)[1:min(end, 8)], ", ") *
    (length(rows) > 8 ? ", … ($(length(rows)) rows)" : "")

# Coordinate names without the missing entries of the named covariates: a
# completion's coordinates are scoped under its source (`x.<draws>…`).
_rk_without_covariate_coordinates(names, covariates) = isempty(covariates) ? names :
    filter(name -> !(_rk_record_root(name) in covariates), names)

"""
    transport_draws(rk::RKBRMI, replay::RKBRMI, draws::AbstractMatrix;
                    resample_covariates, rng=Random.default_rng()) -> Matrix

Map posterior draws of the RK fit `rk` (one draw per row, the fit's
unconstrained coordinates in layout order) onto a forecast `replay =
reprocess(rk, design; resample_covariates, keep_observed=true)`. Every
coordinate the two share is copied by name. The missing entries of each
covariate in `resample_covariates` are the design's, so they are drawn fresh
for each draw: standard normal draws of their non-centered `Normal` /
`LogNormal` law, which given that draw's parameters is exactly the law of the
design's missing values. Pass the same `resample_covariates` as to
`reprocess`: a missing-entry coordinate of the replay never inherits the
fit's draw of the same name, which belongs to a training row.

The result evaluates natively (`prepare_query(replay.model,
rk_bound_plan(replay), (:mu,))`) and through `jax_source(replay.model,
rk_bound_plan(replay))`. Different `rng` streams give different missing
values and the same values at observed rows.
"""
function transport_draws(rk::RKBRMI, replay::RKBRMI, draws::AbstractMatrix;
        resample_covariates, rng::AbstractRNG=Random.default_rng())
    prefix = "transport_draws"
    covariates = _rk_forecast_covariates(replay.plan, resample_covariates, true; prefix)
    from = _rk_layout_coordinate_names(rk)
    to = _rk_bound_coordinate_names(replay)
    size(draws, 2) == length(from) || throw(DimensionMismatch("$prefix: `draws` has " *
        "$(size(draws, 2)) columns, the fit has $(length(from)) coordinates"))
    column = Dict(name => j for (j, name) in enumerate(from))
    out = Matrix{promote_type(eltype(draws), Float64)}(undef, size(draws, 1), length(to))
    for (k, name) in enumerate(to)
        if _rk_record_root(name) in covariates
            randn!(rng, view(out, :, k))
        else
            j = get(column, name, nothing)
            j === nothing && throw(ArgumentError("$prefix: the replay's coordinate " *
                "`$name` is not one of the fit's; is `replay` a forecast " *
                "`reprocess` of `rk`?"))
            out[:, k] .= view(draws, :, j)
        end
    end
    out
end

# A replay whose coordinates differ from the fit's. A `@plate` cell latent has
# one draw per cell entry, so new cells change it; no grouping resample covers
# that, so the refusal names the latent.
function _rk_refuse_replay_coordinates(plan, fitted_names, replay_names; prefix)
    count_of(names, root) = count(name -> _rk_record_root(name) === root, names)
    latents = [record.name for record in _rk_coordinate_records(plan)
        if record.kind === :cell_latent && count_of(fitted_names, record.declaration) !=
            count_of(replay_names, record.declaration)]
    isempty(latents) || _brm_replay_error(:data_mismatch,
        "The new data's `@plate` cells change the fitted cell-latent coordinates, so the fit's draws do not apply.",
        "$prefix: the new data's `@plate` cells give the cell latent(s) " *
        "$(join(("`$name`" for name in latents), ", ")) a different number of " *
        "draws than the fit's cells ($(length(fitted_names)) fitted coordinates, " *
        "$(length(replay_names)) on the replay). A cell latent's draws belong to " *
        "the fit's cells: replay onto those cells, or rebuild with " *
        "`freeze_constants=false` for new cells.";
        detail="cell latent(s): $(join(latents, ", ")) ($(length(fitted_names)) fitted coordinates, $(length(replay_names)) on the replay)")
    _rk_fitted_coordinates_error(prefix, fitted_names, replay_names)
end

# The emitted program a backend's queries read, and the coordinate names its
# binding packs (ReactiveKernels package extension).
function _rk_retained_program end
function _rk_bound_coordinate_names end

_rk_same_callables(a::_RKEmittedProgram, b::_RKEmittedProgram) =
    _rk_same_bindings(a.bindings, b.bindings)
_rk_same_bindings(a, b) = length(a) == length(b) &&
    all(((x, y),) -> first(x) === first(y) && last(x) === last(y), zip(a, b))

# Latent values that belong to the training rows themselves (an exact GP's
# values at its locations, an AR/DAR path over its time steps, measurement-
# error latents, structured group fields) have no meaning at other rows, and
# a replay with the same number of rows would silently reinterpret them: the
# program places them by row position.
#
# A walk (`cdar`, `rw`) is not among them. Its latent values belong to the
# cells of its fitted grid, which the program computes from fit-role inputs
# (the training columns on a replay), and each row finds its cell by value
# (`brm_walk_positions`). Planning keeps that grid and refuses a row off it
# (`_brm_walk_grid`), so a replay reads the fitted walk.
const _RK_ROW_LATENT_TERMS = (gp="an exact `gp(...)`", ar="an `ar(...)` path",
    dar="a `dar(...)` path", me="a measurement-error `me(...)`",
    structured="a structured group field")
function _rk_check_replay_terms(plan, groups::Set{Symbol}; prefix)
    for predictor in _rk_regression(plan).predictors, term in predictor.terms
        # Under `resample_groups` the walk's grid would hold the new levels,
        # whose innovations a design binder does not supply yet.
        term.kind === :cdar && term.options.group in groups && error(
            "$prefix: `resample_groups` names `$(term.options.group)`, the levels ",
            "of a `cdar(...)` walk of `$(predictor.name)`. Redrawing a walk's levels ",
            "is not built on RKBRMI yet; SBBRMI's `reprocess` redraws them. Replay ",
            "onto the fitted levels, or rebuild with `freeze_constants=false`")
        haskey(_RK_ROW_LATENT_TERMS, term.kind) || continue
        error("$prefix: $(_RK_ROW_LATENT_TERMS[term.kind]) term of `$(predictor.name)` " *
            "holds latent values of the training rows, which do not carry to new " *
            "rows; rebuild with `freeze_constants=false`")
    end
end

# Plain blocks read their levels from a fit-role copy of the grouping column;
# `mm(...)` and `gr(...; by=...)` blocks still read the bound columns' levels,
# so a replay of their groups is refused unless they are resampled.
# Finite level-correlation factors cover the fitted level set; new levels
# would need a larger one. Coordinate multigroup fields instead share fixed
# spatial weights and evaluate the field at the new levels' locations.
Base.@nospecializeinfer function _rk_refuse_level_correlated_resample(@nospecialize(brmi),
        groups::Set{Symbol}; prefix)
    isempty(groups) && return nothing
    correlated = Symbol[_brm_grouping_column(d) for d in _brm_group_declarations(brmi)
                        if !isnothing(_brm_declaration_level_cor(d))]
    for predictor in linear_predictors(brmi)
        operation = linear_predictor_op(brmi, predictor.name)
        isnothing(operation) && continue
        for term in _brm_additive_terms(last(getargs(operation, 2)))
            term isa ExprColumn && getf(term) === hsgp || continue
            kw = getkwargs(term)
            haskey(kw, :cor) && !_brm_multigroup_coordinates_form(kw.cor) &&
                push!(correlated, name(kw.by))
        end
    end
    hit = sort!(collect(intersect(groups, correlated)))
    isempty(hit) || error(
        "$prefix: `resample_groups` names $(hit), whose levels are correlated " *
        "(`gr(...; cor=...)` / `hsgp(...; by=..., cor=...)`): the correlation " *
        "covers the fitted levels only, and new levels of a level-correlated " *
        "grouping are not implemented")
    nothing
end

# A grouped HSGP (`hsgp(...; by=g)`) sizes its per-level rows (the
# standardized basis weights `<term>.z`, and the level effects of a
# `log(sd(hsgp(...))) ~ 1 + (1 | g)` hyper-predictor) by its in-graph level
# set, so a resampled replay keeps the fit's program and draws new levels as
# its own coordinates, and a design binder takes them in HAVE. An
# `orthogonal_to=` projection is fitted on each level's training rows, which a
# new level does not have, so resampling its grouping is refused, as on SBBRMI.
Base.@nospecializeinfer function _rk_refuse_grouped_hsgp_resample(@nospecialize(brmi),
        groups::Set{Symbol}; prefix)
    isempty(groups) && return nothing
    projected = Symbol[]
    for predictor in linear_predictors(brmi)
        operation = linear_predictor_op(brmi, predictor.name)
        isnothing(operation) && continue
        for term in _brm_additive_terms(last(getargs(operation, 2)))
            term isa ExprColumn && getf(term) === hsgp || continue
            kw = getkwargs(term)
            haskey(kw, :by) && haskey(kw, :orthogonal_to) || continue
            # A coordinate multigroup field refuses it while planning, naming
            # its per-level projection fits (`_rk_plan_level_coordinates!`).
            haskey(kw, :cor) && _brm_multigroup_coordinates_form(kw.cor) && continue
            push!(projected, name(kw.by))
        end
    end
    hit = sort!(collect(intersect(groups, projected)))
    isempty(hit) || error(
        "$prefix: `resample_groups` names $(hit), the grouping of a grouped " *
        "`hsgp(...; by=..., orthogonal_to=...)`: each level's projection is " *
        "fitted on that level's training rows, which a new level does not have, " *
        "so its projection is undefined")
    nothing
end

function _rk_check_replay_groupings(plan, groups::Set{Symbol}; prefix)
    for bucket in _rk_regression(plan).ranef_buckets
        grouping = bucket.grouping
        grouping.form === :plain && continue
        columns = Symbol[grouping.columns...]
        grouping.by === nothing || push!(columns, grouping.by)
        all(in(groups), columns) && continue
        error("$prefix: `$(grouping.form)(...)` random-effect blocks do not " *
            "freeze their group levels yet; name $(columns) in " *
            "`resample_groups` and supply their effects, or rebuild with " *
            "`freeze_constants=false`")
    end
end

# Diagnose a member's unknown labels in the authored namespace before a
# lifted graph lookup loses the collection key and the record-field spelling.
Base.@nospecializeinfer function _rk_check_member_replay_groups(@nospecialize(source), records,
        @nospecialize(fitted), @nospecialize(design), groups; prefix)
    axes = _brm_collection_paths(source)
    for r in records
        r.kind === :cell_component || continue
        axis = get(axes, (r.kernel, r.name), nothing)
        axis === nothing && continue
        fields = Dict(port.column => field for (field, port) in pairs(axis.ports))
        for levels in r.member_levels
            haskey(fitted, levels.level_set) || continue
            tables = fitted[levels.level_set]
            for column in levels.columns
                column in groups && continue
                _brm_df_has_column(design, column) || continue
                cells = _brm_df_column(design, column)
                field = get(fields, column, column)
                for (i, key) in enumerate(axis.keys)
                    labels = Set(tables[i])
                    for label in cells[i]
                        label in labels && continue
                        error("$prefix: member $(repr((axis.collection, key))) grouping " *
                            "`$field` contains unseen level $(repr(label)); name `:$field` " *
                            "in `resample_groups` to draw its levels")
                    end
                end
            end
        end
    end
    nothing
end

# A replay value the backend could not compute from the replay rows. The
# replay data lacks it, and reading it raises the cause.
struct _BRMReplayFailure
    message::String
end

# Planning a replay's rebound model under its frozen replay
# (`_brm_with_frozen_replay`): a value, not a closure over the model, whose type
# spells its columns, so it compiles once for every model. `extend`, when given,
# is the fit's `(completions, car_units)` to plan with.
struct _RKFrozenPlanning
    brmi::Any
    constants::Dict{Symbol,Any}
    extend::Any
    # The fit's activity decision (`_RKStructuralPlan.inactive`).
    inactive::Any
    Base.@nospecializeinfer _RKFrozenPlanning(@nospecialize(brmi),
            constants, extend, inactive) = new(brmi, constants, extend, inactive)
end
function (p::_RKFrozenPlanning)()
    constants = p.constants
    plan = _brm_rk_plan(p.brmi; inactive=p.inactive,
        fitted_constants=(name, _source) -> get(constants, name, nothing))
    p.extend === nothing && return plan
    completions, car_units = p.extend
    _rk_plan_car_units(_rk_plan_completions(plan, completions), car_units)
end

# The model bound to a replay's rows, and the fit's levels, anchors and constants
# those rows are read with. Planning read them so. What is computed from the
# rows later, as the designs adaptive centring projects on, does too
# (`_rk_on_own_rows`).
struct _RKReplayRows
    brmi::Any
    constants::Dict{Symbol,Any}
    frozen::_BRMFrozenReplay
    Base.@nospecializeinfer _RKReplayRows(@nospecialize(brmi), constants, frozen) =
        new(brmi, constants, frozen)
end

# `f(brmi)` on the model bound to the rows `rk.plan` holds.
function _rk_on_own_rows(f, @nospecialize(rk::RKBRMI))
    rows = rk.replay_rows
    rows === nothing && return f(rk.parent)
    _brm_with_frozen_replay(rows.frozen) do
        # As the fit's `parent`: constants evaluated, prior addresses resolved.
        f(_brm_resolve_prior_addresses(_brm_evaluate_constants(rows.brmi;
            fitted=(name, _source) -> get(rows.constants, name, nothing))))
    end
end

# Replay data with some values supplied by the backend: an omitted response
# standing in as a `_BRMAbsentResponse`, a resolved constant, or a data-only
# assignment evaluated on the replay rows (`_BRMReplayFailure` when it cannot be).
# Planning-time only. Its `data` is untyped: the design's type spells the
# model's columns, and every rebind and closure over this view would compile
# once per model (snag `brm-methods-spec-39436695`).
struct _BRMReplayData
    data::Any
    values::Dict{Symbol,Any}
end
function Base.hasproperty(d::_BRMReplayData, key::Symbol)
    values = getfield(d, :values)
    haskey(values, key) ? !(values[key] isa _BRMReplayFailure) :
        hasproperty(getfield(d, :data), key)
end
function Base.getproperty(d::_BRMReplayData, key::Symbol)
    values = getfield(d, :values)
    haskey(values, key) || return getproperty(getfield(d, :data), key)
    value = values[key]
    value isa _BRMReplayFailure && error(value.message)
    value
end

# A replay's entry point copies `data` before it builds this view, and the
# backend computed `values`, so rebinding to the view copies nothing.
_brm_owned_data(d::_BRMReplayData) =
    _BRMReplayData(_brm_owned_data(getfield(d, :data)), getfield(d, :values))
_brm_sealed_data(d::_BRMReplayData) =
    _BRMReplayData(_brm_sealed_data(getfield(d, :data)), getfield(d, :values))
_brm_rebind_pass(d::_BRMReplayData) = _brm_rebind_frame(d)

# A constant's value for this replay, which the frame carries under the
# constant's name wherever it is nested.
function _brm_replay_constant(d::_BRMReplayData, key::Symbol)
    value = get(getfield(d, :values), key, nothing)
    isnothing(value) ? _brm_replay_constant(getfield(d, :data), key) : value
end

# Raise why the replay data lacks `key` when the backend could not compute it.
_brm_raise_replay_failure(_data, _key::Symbol) = nothing
function _brm_raise_replay_failure(d::_BRMReplayData, key::Symbol)
    value = get(getfield(d, :values), key, nothing)
    value isa _BRMReplayFailure && error(value.message)
    nothing
end

# A frozen replay keeps each `car(area; edges=..., nodes=...)` term's fitted
# graph and reads only `area`, so edge vectors, and a declared `nodes=` vector,
# the new data omits keep their fitted values. A fresh replay rebuilds the
# graph from the new data and needs them.
Base.@nospecializeinfer function _rk_car_fitted_edges(@nospecialize(brmi::BRMI),
        @nospecialize(new_data), training)
    edges = Dict{Symbol,Any}()
    for predictor in linear_predictors(brmi)
        operation = linear_predictor_op(brmi, predictor.name)
        isnothing(operation) && continue
        for term in _brm_additive_terms(last(getargs(operation, 2)))
            term isa ExprColumn && getf(term) === car || continue
            kw = getkwargs(term)
            for column in (haskey(kw, :nodes) ? (kw.edges..., kw.nodes) : kw.edges)
                key = name(column)
                _brm_df_has_column(new_data, key) || (edges[key] = training[key])
            end
        end
    end
    edges
end

# The responses without the placeholders, whose laws carry prior density
# (`_rk_placeholder_names`). A scalar such a law reads is a prior input.
_rk_data_response_names(plan) =
    Tuple(setdiff(_rk_observed_names(plan), _rk_placeholder_names(plan)))

function _rk_resample_group_set(groups; prefix)
    groups === nothing && return Set{Symbol}()
    groups isa Symbol && return Set{Symbol}((groups,))
    names = collect(groups)
    all(g -> g isa Symbol, names) || error(
        "$prefix: `resample_groups` expects a Symbol or a collection of Symbols")
    Set{Symbol}(names)
end

# Record selectors name authored fields. Project them to the same columns
# replay binds, including every margin attached through parentblock(:id).
# `brmi` is the authored model (`brm_source`), whose collection axes these
# are. Its columns are read from the model a backend lowers, with relative
# prior addresses resolved as in `parent(rk)`: an `optional(...)` prior the
# model lacks would otherwise fail preparation here. `state` holds the fit's
# levels where `brmi` has a replay's rows.
Base.@nospecializeinfer function _rk_resample_group_set(@nospecialize(brmi::BRMI), groups; prefix,
        state=nothing)
    requested = _rk_resample_group_set(groups; prefix)
    isempty(requested) && return requested
    selected = copy(requested)
    training = nothing
    for axis in _brm_collection_axes(brmi)
        projections = [column => field for (column, field) in axis.parent_groups]
        append!(projections, (port.column => field for (field, port) in pairs(axis.ports)))
        for (column, field) in projections
            field in requested || continue
            push!(selected, column)
            training === nothing &&
                (training = _rk_training_columns(_rk_on_fitted_levels(
                    _brm_resolve_prior_addresses, brmi, state)))
            haskey(training, field) || delete!(selected, field)
        end
    end
    selected
end

# Full selection has the ordinary joint population law. Partial selection
# needs a conditional redraw given the margins retained from the fitted draw.
function _rk_refuse_partial_joint_resample(brmi, groups; prefix)
    for (key, bucket) in _sb_collect_id_buckets(brmi)
        _sb_bucket_joins_columns(bucket) || continue
        columns = name.(_sb_bucket_group_columns(bucket))
        hit = intersect(groups, columns)
        isempty(hit) || all(in(groups), columns) || error(
            "$prefix: resampling only $(collect(hit)) of joined block `|$(first(key))|` " *
            "requires the fitted margins; keep `freeze_constants=true` for a conditional redraw")
    end
    nothing
end

# The training data a frozen fit reads, by column name: the materialized
# columns planning reads, and the raw value of any other data column.
Base.@nospecializeinfer function _rk_training_columns(@nospecialize(brmi::BRMI))
    columns = Dict{Symbol,Any}()
    for op in _brm_operation_values(brmi)
        _rk_raw_data_columns!(columns, op)
    end
    merge!(columns, _brm_backend_context(brmi; retain_mm_sources=true).data)
    columns
end

# A fit's numeric scalar inputs. They carry no training rows and can supply
# omitted replay fields. A present field cannot silently change a prior: where
# the fitted program holds it as a literal, the program identity check sees the
# change; where the program reads it by name, `_rk_check_replay_priors` does.
Base.@nospecializeinfer _rk_scalar_data(@nospecialize(brmi::BRMI)) = Dict{Symbol,Any}(name => deepcopy(value)
    for (name, value) in _rk_training_columns(brmi) if value isa Real)
Base.@nospecializeinfer _rk_replay_scalars(@nospecialize(rk::RKBRMI)) = merge(_rk_scalar_data(parent(rk)),
    _rk_prior_arrays(rk.plan, _rk_training_columns(parent(rk))))
Base.@nospecializeinfer function _rk_omitted_scalars(scalars, @nospecialize(new_data))
    omitted = Dict{Symbol,Any}()
    for (name, value) in scalars
        _brm_df_has_column(new_data, name) || (omitted[name] = value)
    end
    omitted
end

# The names the laws of a program's sampled declarations read, directly or
# through the assignments they read. An observation's law is no prior, and a
# call passes an input to a prior in its own body or through a returned
# value that another prior reads. A placeholder
# (`_rk_placeholder_names`) is observed only to carry prior density, so its
# law, in the program or in the callee it is passed to, reads priors.
_rk_prior_reads(emitted::_RKEmittedProgram, observed, placeholders=()) =
    _rk_law_inputs(emitted.main, Set{Symbol}(observed), Dict{Symbol,Any}(part.name => part
        for part in map(_rk_definition_parts, emitted.defs)), Dict{Any,Set{Symbol}}(),
        Set{Symbol}(placeholders))

function _rk_definition_parts(definition)
    signature, statements = _rk_definition_body(definition).args
    parameter(arg) = Meta.isexpr(arg, :(::)) ? first(arg.args) : arg
    (; name=first(signature.args), parameters=map(parameter, signature.args[2:end]), statements)
end

function _rk_law_inputs(statements, observed, callees, inputs, placeholders, result=nothing)
    # A prior can read a component's return or one named field of it.
    # Trace that value like an assignment, only at the call that reads it.
    reads = Set{Union{Symbol,Pair{Symbol,Symbol}}}()
    if result === :return
        body = Meta.isexpr(statements, :block) ? statements.args : (statements,)
        for line in body
            Meta.isexpr(line, :return, 1) && _rk_value_names!(reads, only(line.args))
        end
    elseif result !== nothing
        push!(reads, result)
    end
    assigned = Dict{Symbol,Vector{Any}}()
    _rk_scan_laws!(reads, assigned, statements, observed, callees, inputs, placeholders)
    pending = collect(reads)
    while !isempty(pending)
        key = pop!(pending)
        target, field = key isa Pair ? key : (key, :return)
        for value in get(assigned, target, ())
            dependencies = eltype(reads)[]
            if Meta.isexpr(value, :call, 3) && first(value.args) in (:~, :.~)
                _rk_law_reads!(dependencies, last(value.args), callees, inputs, placeholders, field)
            else
                _rk_value_names!(dependencies, value)
            end
            for name in dependencies
                name in reads || (push!(reads, name); push!(pending, name))
            end
        end
    end
    Set{Symbol}((key isa Pair ? first(key) : key) for key in reads)
end

_rk_scan_laws!(_reads, _assigned, _statement, _observed, _callees, _inputs, _placeholders) = nothing
function _rk_scan_laws!(reads, assigned, statement::Expr, observed, callees, inputs, placeholders)
    scan(s) = _rk_scan_laws!(reads, assigned, s, observed, callees, inputs, placeholders)
    if statement.head === :call && length(statement.args) == 3 &&
            first(statement.args) in (:~, :.~)
        target = _rk_emitted_observation_name(statement.args[2])
        target in observed && return nothing
        law = statement.args[3]
        _rk_law_reads!(reads, law, callees, inputs, placeholders)
        # Keep the call for a later law that reads its value.
        if target !== nothing && Meta.isexpr(law, :call) && haskey(callees, first(law.args))
            push!(get!(assigned, target, Any[]), statement)
        end
    elseif statement.head === :(=)
        for name in _rk_source_lhs!(Set{Symbol}(), first(statement.args))
            push!(get!(assigned, name, Any[]), last(statement.args))
        end
    elseif statement.head === :for
        scan(last(statement.args))
    elseif statement.head in (:macrocall, :block)
        foreach(scan, statement.args)
    end
    nothing
end

function _rk_law_reads!(reads, law, callees, inputs, placeholders, result=nothing)
    callee = Meta.isexpr(law, :call) ? get(callees, first(law.args), nothing) : nothing
    callee === nothing && return _rk_value_names!(reads, law)
    arguments = law.args[2:end]
    # Inside a definition, `~` on a parameter observes what the caller passes,
    # unless the caller passes a placeholder.
    carried = length(arguments) == length(callee.parameters) ?
        Set{Symbol}(parameter for (parameter, argument) in zip(callee.parameters, arguments)
            if argument isa Symbol && argument in placeholders) : Set{Symbol}()
    used = get!(inputs, (callee.name, sort!(collect(carried)), result)) do
        _rk_law_inputs(callee.statements, setdiff(Set{Symbol}(callee.parameters), carried),
            callees, inputs, carried, result)
    end
    # What its laws read that it neither takes nor defines is the caller's value:
    # a block's law reads a prior's input freely (`_RKBlockBody`).
    locals = _rk_source_symbols!(Set{Symbol}(), collect(Any, callee.parameters))
    _rk_source_assignments!(locals, callee.statements)
    _rk_source_outputs!(locals, callee.statements)
    union!(reads, setdiff(used, locals))
    length(arguments) == length(callee.parameters) || return _rk_value_names!(reads, law)
    for (parameter, argument) in zip(callee.parameters, arguments)
        parameter in used && _rk_value_names!(reads, argument)
    end
    reads
end

# The names a value reads: not call heads, broadcast callees or keyword names.
_rk_value_names!(names, _value) = names
_rk_value_names!(names, value::Symbol) = push!(names, value)
function _rk_value_names!(names, value::Expr)
    if Meta.isexpr(value, :., 2) && value.args[2] isa QuoteNode &&
            value.args[2].value isa Symbol
        # In a plate, m[i].location still reads the named field of m.
        base = first(value.args)
        while Meta.isexpr(base, :ref)
            foreach(index -> _rk_value_names!(names, index), base.args[2:end])
            base = first(base.args)
        end
        base isa Symbol && return push!(names, base => value.args[2].value)
        return _rk_value_names!(names, base)
    end
    skip = value.head in (:call, :kw, :macrocall) ||
        (value.head === :. && !(last(value.args) isa QuoteNode)) ? 1 : 0
    foreach(arg -> _rk_value_names!(names, arg), value.args[skip+1:end])
    names
end

# A scalar the program reads by name is the same program at any value, so the
# identity check cannot see a design change the law that reads it. Refuse it
# with that check's error. A scalar no law reads is a design input.
Base.@nospecializeinfer function _rk_check_replay_priors(emitted, plan, scalars,
        @nospecialize(new_data); prefix, state_version::Union{Nothing,VersionNumber}=nothing)
    reads = _rk_prior_reads(emitted, _rk_data_response_names(plan), _rk_placeholder_names(plan))
    fitted, replay = String[], String[]
    for name in sort!(collect(intersect(reads, keys(scalars))))
        _brm_df_has_column(new_data, name) || continue
        value = _brm_df_column(new_data, name)
        isequal(value, scalars[name]) && continue
        shown = sprint(show, value; context=:limit => true)
        push!(fitted, "prior input: $name = $(scalars[name])")
        push!(replay, "prior input: $name = $shown")
    end
    _rk_check_replay_program(fitted, replay; prefix, state_version)
end

# What a frozen replay fits from (`_BRMFrozenReplay`): the fit's data columns
# and each data-only assignment's training value, which a fit
# (`standardize(tt)`) reads like a column (`_brm_resolve_data_assignments`).
Base.@nospecializeinfer function _rk_frozen_training(@nospecialize(brmi::BRMI))
    brmi = _rk_separate_assignment_inputs(brmi)
    training = _rk_training_columns(brmi)
    resolved, _ = _brm_resolve_constants(brmi; prefix="RK replay")
    _, assignments = _brm_resolve_data_assignments(resolved; prefix="RK replay")
    foreach(a -> training[a.name] = a.value, assignments)
    training
end

_rk_raw_data_columns!(columns, x) =
    _rk_raw_data_columns!(columns, x, _BRMVisitedDeclarations())
_rk_raw_data_columns!(columns, _x, _seen) = columns
function _rk_raw_data_columns!(columns, x::NamedColumn, seen)
    backing = parent(x)
    backing isa DataColumn && (columns[name(x)] = parent(backing))
    _brm_first_visit!(seen, x) && _rk_raw_data_columns!(columns, backing, seen)
    columns
end
_rk_raw_data_columns!(columns, @nospecialize(x::ExprColumn), seen) =
    (_brm_foreach_child((@nospecialize(a)) -> _rk_raw_data_columns!(columns, a, seen), x);
        columns)
_rk_raw_data_columns!(columns, x::JointResponseColumn, seen) =
    (foreach(a -> _rk_raw_data_columns!(columns, a, seen), joint_response_columns(x)); columns)

# The program as text, for every identity and replay check that compares it.
# A macro call keeps the place it was written (`#= file:line =#`), which
# `remove_linenums!` leaves in place. For an emitted `ReactiveKernels.@kernel`
# that is BRM's own source file in this installation (its depot slug, its line)
# or a source provider's file in the consumer's checkout, so the same model read
# differently from another checkout, depot, host or BRM release. The text puts
# every macro call at `LineNumberNode(0)`, as the emitter's generated calls
# already are; a program without such a call keeps its text.
# A program that states blocks as their law also holds BRM's standard overlay
# (`_rk_law_overlay`): it fixes the parametrization a fit's coordinates, a
# checkpoint and a carried posterior are in, so it is part of the identity.
function _rk_program_statements(emitted::_RKEmittedProgram)
    overlay = _rk_law_overlay(emitted)
    vcat(["definition: " * _rk_program_text(d) for d in emitted.defs],
        [_rk_statement_text(s) for s in emitted.main.args if !(s isa LineNumberNode)],
        overlay === nothing ? String[] : ["overlay: " * _rk_program_text(s)
            for s in overlay.args if !(s isa LineNumberNode)],
        ["binding: " * string(first(b)) for b in emitted.bindings])
end
_rk_program_text(x) = sprint(Base.show_unquoted,
    _rk_unlocated(Base.remove_linenums!(_brm_strip_docs(x))))
_rk_statement_text(statement) = "statement: " * _rk_program_text(statement)

_rk_unlocated(x) = x
function _rk_unlocated(x::Expr)
    unlocated = _brm_map_args(_rk_unlocated, x)
    args = unlocated.args
    x.head === :macrocall && length(args) >= 2 && args[2] isa LineNumberNode &&
        (args[2] = LineNumberNode(0))
    unlocated
end

# A statement stored with its macro calls' places (a fitted state exported
# before 0.2.228), as `_rk_program_statements` now writes it.
_rk_unlocated_statement(statement::AbstractString) = _brm_unlocated_text(statement)

# A statement a fitted state stored, as this BRM writes it. Each emission change
# that only rewrote how a statement reads, not what the program computes, adds
# its rewrite here, so a state exported before the change still replays (snag
# `simulator-bundle-fa889214`): macro calls without their places (0.2.228), a
# ragged join's columns as one tuple (0.2.270) and each of them once (0.3.0). A
# rewrite that needs more than the statement goes in `_rk_stored_program`. A
# change of what the program
# computes adds none, and the replay refuses a state exported before it by its
# first differing statement. `test/rk_fitted_state_versions.jl` holds the
# programs released versions exported.
_rk_stored_statement(statement::AbstractString) =
    _rk_scaled_group_stored_statement(_rk_rowed_joint_observation(
        _rk_tupled_ragged_axes(_rk_unlocated_statement(statement))))

# Scaled group-level definitions (`brm_scaled_*group_effects`) formerly took
# their derived scale vector as `tau` directly, so `<block>.tau` was no port in
# the graph and the overlay read the passed vector (`<block>_tau`). The formal
# parameter is now `scales` and `tau = scales` defines `<block>.tau`, with the
# same coordinates, density and gradient. Stored programs keep replaying, and
# checkpoint identities keep the earlier spelling (`_rk_identity_program`).
function _rk_scaled_group_def_parts(line::AbstractString)
    startswith(line, "definition: brm_scaled_") || return nothing
    ex = Meta.parse(chopprefix(line, "definition: "); raise=false)
    Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :call) &&
        Meta.isexpr(ex.args[2], :block) || return nothing
    sig = ex.args[1]
    body = Base.remove_linenums!(ex.args[2])
    callee = sig.args[1]
    callee isa Symbol && startswith(string(callee), "brm_scaled_") &&
        occursin("group_effects", string(callee)) || return nothing
    (; sig, body, callee)
end

function _rk_scaled_group_stored_def(line::AbstractString)
    parts = _rk_scaled_group_def_parts(line)
    parts === nothing && return line
    (; sig, body) = parts
    i = findfirst(==(:tau), sig.args[2:end])
    i === nothing && return line
    args = copy(sig.args)
    args[i + 1] = :scales
    stmts = Any[Expr(:(=), :tau, :scales); body.args]
    "definition: " * _rk_program_text(Expr(:(=), Expr(:call, args...), Expr(:block, stmts...)))
end

function _rk_scaled_group_identity_def(line::AbstractString)
    parts = _rk_scaled_group_def_parts(line)
    parts === nothing && return line
    (; sig, body) = parts
    i = findfirst(==(:scales), sig.args[2:end])
    i === nothing && return line
    !isempty(body.args) && body.args[1] == Expr(:(=), :tau, :scales) || return line
    args = copy(sig.args)
    args[i + 1] = :tau
    "definition: " * _rk_program_text(Expr(:(=), Expr(:call, args...),
        Expr(:block, body.args[2:end]...)))
end

function _rk_scaled_group_tau_expr(lhs)
    lhs isa Symbol && return Symbol(lhs, :_tau)
    if Meta.isexpr(lhs, :., 2) && lhs.args[2] isa QuoteNode && lhs.args[2].value isa Symbol
        return Expr(:., lhs.args[1], QuoteNode(Symbol(lhs.args[2].value, :_tau)))
    end
    nothing
end

function _rk_replace_expr(ex, from, to)
    ex == from && return to
    ex isa Expr || return ex
    Expr(ex.head, (_rk_replace_expr(a, from, to) for a in ex.args)...)
end

function _rk_scaled_group_stored_overlay(line::AbstractString)
    startswith(line, "overlay: ") || return line
    ex = Meta.parse(chopprefix(line, "overlay: "); raise=false)
    Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :., 2) &&
        ex.args[1].args[2] == QuoteNode(:b) || return line
    lhs = ex.args[1].args[1]
    old_tau = _rk_scaled_group_tau_expr(lhs)
    old_tau === nothing && return line
    new_tau = Expr(:., lhs, QuoteNode(:tau))
    rhs = _rk_replace_expr(ex.args[2], old_tau, new_tau)
    rhs == ex.args[2] && return line
    "overlay: " * _rk_program_text(Expr(:(=), ex.args[1], rhs))
end

_rk_scaled_group_stored_statement(statement::AbstractString) =
    _rk_scaled_group_stored_overlay(_rk_scaled_group_stored_def(statement))

function _rk_scaled_group_scale_map(emitted::_RKEmittedProgram)
    scaled_pos = Dict{Symbol,Int}()
    submodels = Dict{Symbol,Any}()
    for def in emitted.defs
        _rk_source_definition(def).kind === :rkppl || continue
        parts = _rk_definition_parts(def)
        submodels[parts.name] = parts
        startswith(string(parts.name), "brm_scaled_") &&
            occursin("group_effects", string(parts.name)) || continue
        i = findfirst(==(:scales), parts.parameters)
        i === nothing && continue
        stmts = [s for s in parts.statements.args if !(s isa LineNumberNode)]
        !isempty(stmts) && stmts[1] == Expr(:(=), :tau, :scales) || continue
        scaled_pos[parts.name] = i
    end
    pairs = Pair{Any,Any}[]
    isempty(scaled_pos) && return pairs
    qualify(prefix, sym) = prefix === nothing ? sym :
        sym isa Symbol ? Expr(:., prefix, QuoteNode(sym)) :
        Meta.isexpr(sym, :., 2) ? Expr(:., qualify(prefix, sym.args[1]), sym.args[2]) : sym
    function walk(block, prefix)
        for (lhs, rhs) in _rk_law_calls!(Tuple{Any,Expr}[], block)
            callee = rhs.args[1]
            full_lhs = qualify(prefix, lhs)
            pos = get(scaled_pos, callee, 0)
            if pos > 0 && length(rhs.args) >= pos + 1
                push!(pairs, Expr(:., full_lhs, QuoteNode(:tau)) =>
                    qualify(prefix, rhs.args[pos + 1]))
            elseif haskey(submodels, callee)
                walk(submodels[callee].statements, full_lhs)
            end
        end
    end
    walk(emitted.main, nothing)
    pairs
end

function _rk_rewrite_scaled_overlays(lines::Vector{String}, pairs; reverse::Bool=false)
    isempty(pairs) && return lines
    map(lines) do line
        startswith(line, "overlay: ") || return line
        ex = Meta.parse(chopprefix(line, "overlay: "); raise=false)
        Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :., 2) &&
            ex.args[1].args[2] == QuoteNode(:b) || return line
        target = Expr(:., ex.args[1].args[1], QuoteNode(:tau))
        rhs = ex.args[2]
        for (new_tau, old_tau) in pairs
            new_tau == target || continue
            from, to = reverse ? (old_tau, new_tau) : (new_tau, old_tau)
            rhs = _rk_replace_expr(rhs, from, to)
        end
        rhs == ex.args[2] ? line : "overlay: " * _rk_program_text(Expr(:(=), ex.args[1], rhs))
    end
end

# The former emitted joint-response convention grouped vectors of columns by
# row. Read precisely that spelling as explicit row draws; ordinary whole-value
# multivariate observations and other statements retain their meaning.
function _rk_rowed_joint_observation(statement::AbstractString)
    startswith(statement, "statement: [") || return statement
    ex = Meta.parse(chopprefix(statement, "statement: "); raise=false)
    Meta.isexpr(ex, :call, 3) && ex.args[1] === :~ || return statement
    lhs, rhs = ex.args[2], ex.args[3]
    Meta.isexpr(lhs, :vect) && length(lhs.args) >= 2 &&
        all(x -> x isa Symbol, lhs.args) || return statement
    Meta.isexpr(rhs, :call, 3) && rhs.args[1] === :MvNormalCholesky || return statement
    means, factor = rhs.args[2], rhs.args[3]
    Meta.isexpr(means, :vect) && length(means.args) == length(lhs.args) &&
        all(x -> x isa Symbol, means.args) && factor isa Symbol || return statement
    _rk_statement_text(_rk_ast_joint_rows(lhs.args, means.args, factor))
end

# Checkpoint identities keep the joint observation's former spelling. Its law,
# coordinates and bound data are unchanged; only the displayed program uses
# explicit row draws. This does not lower or execute the older RKPPL syntax.
function _rk_joint_identity_statement(statement::AbstractString)
    startswith(statement, "statement: eachrow(hcat(") || return statement
    ex = Meta.parse(chopprefix(statement, "statement: "); raise=false)
    Meta.isexpr(ex, :call, 3) && ex.args[1] === :.~ || return statement
    function columns(rows)
        Meta.isexpr(rows, :call, 2) && rows.args[1] === :eachrow || return nothing
        cols = rows.args[2]
        Meta.isexpr(cols, :call) && cols.args[1] === :hcat &&
            length(cols.args) >= 3 && all(x -> x isa Symbol, cols.args[2:end]) ||
            return nothing
        cols.args[2:end]
    end
    outcomes = columns(ex.args[2])
    rhs = ex.args[3]
    Meta.isexpr(rhs, :., 2) && rhs.args[1] === :MvNormalCholesky &&
        Meta.isexpr(rhs.args[2], :tuple, 2) || return statement
    rows, shared = rhs.args[2].args
    means = columns(rows)
    outcomes !== nothing && means !== nothing && length(outcomes) == length(means) &&
        Meta.isexpr(shared, :call, 2) && shared.args[1] === :Ref &&
        shared.args[2] isa Symbol || return statement
    _rk_statement_text(Expr(:call, :~, Expr(:vect, outcomes...),
        Expr(:call, :MvNormalCholesky, Expr(:vect, means...), shared.args[2])))
end

# Older programs indexed the free entries in the body of the plate. Keep
# that spelling for checkpoint identities and recognise it on frozen replay.
# Both names can have suffixes after a collision. Check the entire generated
# definition before translating it, including which density the plate calls.
function _rk_entry_weights_identity(line, definition)
    startswith(line, "definition: #= line 0 =# ReactiveKernels.@kernel(brm_entry_weights_") ||
        return line
    (; name, parameters, statements) = _rk_definition_parts(definition)
    n = length(parameters) - 2
    n > 0 || return line
    function statement(template)
        template.args[1].args[1] = name
        "definition: " * _rk_program_text(Expr(:macrocall, _RK_KERNEL_MACRO, LineNumberNode(0), template))
    end
    for weight in _rk_source_symbols!(Symbol[], statements)
        startswith(string(weight), "brm_value_function") || continue
        line == statement(_rk_entry_weights_template(n, weight)) || continue
        args = [Symbol(:argument_, j) for j in 1:n]
        at = [:($a isa Real ? $a : $a[k]) for a in args]
        return statement(:($name(z, x, $(args...)) = begin
            indices = eachindex(z)
            weights = ReactiveKernels.plate(indices) do k
                $weight(z[k], x[k], $(at...))
            end
            return weights
        end))
    end
    line
end

function _rk_identity_program(emitted::_RKEmittedProgram, plan)
    emitted = _rk_constant_literals(emitted, plan)
    lines = map(_rk_scaled_group_identity_def ∘ _rk_unnamed_failures ∘ _rk_joint_identity_statement,
        _rk_program_statements(emitted))
    for (i, definition) in enumerate(emitted.defs)
        lines[i] = _rk_entry_weights_identity(lines[i], definition)
    end
    _rk_rewrite_scaled_overlays(lines, _rk_scaled_group_scale_map(emitted))
end

# A ragged join's partition statement as BRM wrote it before 0.2.270, the
# columns read through the join as trailing arguments
# (`brm_ragged_rows(names, group, cell, a, b)`), with them as one tuple
# (`…, cell, (a, b))`), as `_rk_emit_kernel_partition!` writes it. Before the
# columns come the names, group and cell (and an ordered join's order), or a
# shared read's earlier rows, names and group; the names end in the columns'
# own. BRM also wrote, and checked, a column once per read of it by the joined
# predictor, until each was written once. Any other statement, and one already
# in this form, is returned as it is.
const _RK_RAGGED_LEADING_ARGUMENTS = (brm_ragged_rows=3, brm_ragged_rows_ordered=4,
    brm_ragged_rows_shared=3)
function _rk_tupled_ragged_axes(statement::AbstractString)
    m = match(r"^statement: (\w+ = brm_ragged_rows\w*\(.*\))$"s, statement)
    m === nothing && return statement
    ex = Meta.parse(m[1]; raise=false)
    Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol && Meta.isexpr(ex.args[2], :call) ||
        return statement
    head, arguments = ex.args[2].args[1], ex.args[2].args[2:end]
    leading = get(_RK_RAGGED_LEADING_ARGUMENTS, head, nothing)
    (leading === nothing || length(arguments) < leading) && return statement
    tupled = length(arguments) == leading + 1 && Meta.isexpr(last(arguments), :tuple)
    columns = tupled ? last(arguments).args : arguments[leading+1:end]
    tupled && allunique(columns) && return statement
    arguments = map(arguments[1:leading]) do argument
        Meta.isexpr(argument, :vect) || return argument
        own = length(argument.args) - length(columns)
        Expr(:vect, argument.args[1:own]..., unique(argument.args[own+1:end])...)
    end
    "statement: " * sprint(Base.show_unquoted, Expr(:(=), ex.args[1],
        Expr(:call, head, arguments..., Expr(:tuple, unique(columns)...))))
end

# Earlier programs did not say what a factorization without a factor means: the
# multigroup coherence named no failure, and an exact GP of known scales called
# the same helper as a sampled one. The values and the density are the same, so
# identities keep the earlier spelling and a stored program is read in this one.
const _RK_COHERENCE_FACTOR_TEXT = _rk_program_text(_RK_COHERENCE_FACTOR)
const _RK_REJECTING_COHERENCE_FACTOR_TEXT = _rk_program_text(_RK_REJECTING_COHERENCE_FACTOR)
_rk_unnamed_failures(line::AbstractString) = replace(line,
    _RK_REJECTING_COHERENCE_FACTOR_TEXT => _RK_COHERENCE_FACTOR_TEXT,
    "brm_known_gp_latent(" => "brm_gp_latent(")
# Each definition of `emitted` that names a failure is matched by its name, so a
# stored definition may still differ in what the other rewrites change.
function _rk_named_failures(stored::Vector{String}, emitted::_RKEmittedProgram, current)
    named, unnamed = _RK_REJECTING_COHERENCE_FACTOR_TEXT, _RK_COHERENCE_FACTOR_TEXT
    for (i, definition) in enumerate(emitted.defs)
        line = current[i]
        rewrite = occursin(named, line) ? unnamed => named :
            occursin("brm_known_gp_latent(", line) ? "brm_gp_latent(" => "brm_known_gp_latent(" :
            continue
        head = findfirst(string(_rk_definition_parts(definition).name, "("), line)
        prefix = line[1:last(head)]
        stored = String[startswith(s, prefix) ? replace(s, rewrite) : s for s in stored]
    end
    stored
end

# A stored program as this BRM writes it for `emitted`: each statement's own
# rewrites (`_rk_stored_statement`), the observation loop rewrite that reads
# the plate's cell column from `emitted`, and the 0.2 -> 0.3 explicit-syntax
# equivalences (`stan_add`/`stan_sub` kernels for `+`/`-`/`.+`/`.-`, and n-ary
# `.+(a, b, c)` / `.*(a, b, c)` for left-nested `(a .+ b) .+ c` / `(a .* b) .* c`).
# `current` is `emitted`'s own text, for a caller that has printed it already.
function _rk_stored_program(program, emitted::_RKEmittedProgram,
        current::Vector{String}=_rk_program_statements(emitted))
    named = _rk_named_failures(map(_rk_stored_statement, program), emitted, current)
    scaled = _rk_rewrite_scaled_overlays(named, _rk_scaled_group_scale_map(emitted); reverse=true)
    rewritten = _rk_cell_looped_observations(scaled, emitted)
    _rk_stored_statement_order(_rk_stored_explicit_program(rewritten, emitted, current), current)
end

# A program stored through 0.3.14 may state a name below its first read: an
# R2D2 term above its allocation simplex, a group-level block above the scalar
# its scale prior reads. This BRM states each name first (`_rk_define_before_use`).
# A statement's role and density do not depend on where it stands, so the same
# statements in another order are the same model: they are read in this
# program's order. The coordinates' order is compared on its own
# (`_rk_fitted_replay_of`); moving a definition up to its reader keeps it.
# `program` is this program's text (`_rk_program_statements`).
function _rk_stored_statement_order(stored::Vector{String}, program::Vector{String})
    current = filter(startswith("statement: "), program)
    places = findall(startswith("statement: "), stored)
    statements = stored[places]
    (statements == current || sort(statements) != sort(current)) && return stored
    ordered = copy(stored)
    ordered[places] = current
    ordered
end

const _RK_STAN_KERNEL_MACRO = Expr(:., :ReactiveKernels, QuoteNode(Symbol("@kernel")))
const _RK_STAN_KERNEL_BODIES = Dict{Symbol,Expr}(
    op => Base.remove_linenums!(Meta.parse(_rk_program_text(def.args[2])))
    for (op, def) in _RK_STAN_BINARY_KERNELS
)

# If `line` is one of BRM's exact 0.2 `stan_add`/`stan_sub` `@kernel`
# definitions (no comments or edits), return `(name, :+)` or `(name, :-)`.
function _rk_stan_kernel_op(line::AbstractString)
    startswith(line, "definition: #= line 0 =# ReactiveKernels.@kernel(") || return nothing
    ex = Meta.parse(chopprefix(line, "definition: "); raise=false)
    _rk_ast_has_error(ex) && return nothing
    "definition: " * _rk_program_text(ex) == line || return nothing
    Meta.isexpr(ex, :macrocall, 3) && ex.args[1] == _RK_STAN_KERNEL_MACRO ||
        return nothing
    def = ex.args[3]
    Meta.isexpr(def, :(=), 2) && Meta.isexpr(def.args[1], :call, 3) || return nothing
    sig = def.args[1]
    sig.args[1] isa Symbol && sig.args[2] === :x && sig.args[3] === :y || return nothing
    body = Base.remove_linenums!(deepcopy(def.args[2]))
    for (op, expected) in _RK_STAN_KERNEL_BODIES
        body == expected && return (sig.args[1], op)
    end
    nothing
end

function _rk_stored_explicit_program(stored::Vector{String}, emitted::_RKEmittedProgram,
        current::Vector{String}=_rk_program_statements(emitted))
    length(stored) >= length(current) && @view(stored[1:length(current)]) == current &&
        return stored
    # Strip BRM's exact 0.2 `stan_add`/`stan_sub` definitions that `emitted` no
    # longer emits, and accept them only if every stripped kernel matched at
    # least one call site in `stored`.
    current_set = Set{String}(current)
    stan_ops = Dict{Symbol,Symbol}()
    stripped = Int[]
    prog_end = something(findfirst(startswith("input: "), stored), length(stored) + 1) - 1
    for i in 1:prog_end
        line = stored[i]
        line in current_set && continue
        found = _rk_stan_kernel_op(line)
        found === nothing && continue
        name, op = found
        haskey(stan_ops, name) && return stored
        stan_ops[name] = op
        push!(stripped, i)
    end
    trimmed = isempty(stripped) ? copy(stored) :
        String[stored[i] for i in eachindex(stored) if !(i in stripped)]
    trimmed_end = prog_end - length(stripped)
    used_stan_ops = Set{Symbol}()
    changed = false
    # A formerly omitted completion may add a definition before this plate.
    # Rewrite only the original full spelling, in its saved position. The
    # program comparison still checks order, missing lines and duplicates.
    for (i, definition) in enumerate(emitted.defs)
        previous = _rk_entry_weights_identity(current[i], definition)
        previous == current[i] && continue
        for j in 1:trimmed_end
            trimmed[j] == previous || continue
            trimmed[j] = current[i]
            changed = true
        end
    end
    # Unfitted statements and their definitions can precede a retained line.
    # Walk both programs in order, leaving every gap in the stored program
    # for _rk_program_less_unfitted to check. Equal lengths pair by position.
    extra = max(0, length(current) - trimmed_end)
    j = 1
    for i in 1:min(trimmed_end, length(current))
        line = trimmed[i]
        pfx = startswith(line, "statement: ") ? "statement: " :
            startswith(line, "definition: ") ? "definition: " : nothing
        s = pfx === nothing || line in current_set ? nothing : _rk_parse_explicit_line(line, pfx)
        while j <= i + extra
            candidate = current[j]
            j += 1
            candidate == line && break
            s === nothing && continue
            c = _rk_parse_explicit_line(candidate, pfx)
            (c === nothing || s == c) && continue
            local_used = Set{Symbol}()
            if _rk_equivalent_emitted_expr(s, c, stan_ops, local_used)
                trimmed[i] = candidate
            else
                pfx == "statement: " || continue
                plate = _rk_explicit_stored_plate(s, c, stan_ops, local_used)
                plate === nothing && continue
                trimmed[i] = _rk_statement_text(plate)
            end
            union!(used_stan_ops, local_used)
            changed = true
            break
        end
    end
    all(in(used_stan_ops), keys(stan_ops)) || return stored
    (changed || !isempty(stripped)) ? trimmed : stored
end

# Only BRM's own spelling can be rewritten. Parsing alone loses comments
# and changes in formatting.
function _rk_parse_explicit_line(line, pfx)
    startswith(line, pfx) || return nothing
    ex = Meta.parse(chopprefix(line, pfx); raise=false)
    _rk_ast_has_error(ex) && return nothing
    pfx * _rk_program_text(ex) == line || return nothing
    _rk_unlocated(Base.remove_linenums!(ex))
end

# A cell can itself have gaps. Translate only the retained expressions,
# including their operator and operand checks. Never fill in a missing write:
# _rk_plate_less_unfitted still has to prove each omission from the roles.
function _rk_explicit_stored_plate(s, c, stan_ops, used)
    stored = _rk_plate_body(s)
    stored === nothing && return nothing
    current = _rk_plate_body(c)
    current !== nothing && 0 < length(stored) < length(current) || return nothing
    loop = last(s.args)
    s.args[1:end-1] == c.args[1:end-1] || return nothing
    first(loop.args) == first(last(c.args).args) || return nothing
    kept = Any[]
    for cell in current
        _rk_equivalent_emitted_expr(stored[length(kept) + 1], cell, stan_ops, used) || continue
        push!(kept, cell)
        length(kept) == length(stored) && break
    end
    length(kept) == length(stored) || return nothing
    Expr(:macrocall, s.args[1:end-1]..., Expr(:for, first(loop.args), Expr(:block, kept...)))
end

function _rk_equivalent_emitted_expr(s, c, stan_ops::Dict{Symbol,Symbol},
        used::Set{Symbol})
    if s isa QuoteNode && c isa QuoteNode
        return _rk_equivalent_emitted_expr(s.value, c.value, stan_ops, used)
    end
    if !(s isa Expr) || !(c isa Expr)
        return typeof(s) === typeof(c) && isequal(s, c)
    end
    # A model value's unary negation as BRM wrote it before 0.3.17, `-x`, matching
    # the broadcast `(-).(x)` it writes now: the same entries, now fused with the
    # dotted calls around them. Authored cell code keeps its own `-x` on both sides.
    if Meta.isexpr(s, :call, 2) && s.args[1] === :- &&
            Meta.isexpr(c, :., 2) && c.args[1] === :- && Meta.isexpr(c.args[2], :tuple, 1)
        local_used = Set{Symbol}()
        _rk_equivalent_emitted_expr(s.args[2], only(c.args[2].args), stan_ops, local_used) ||
            return false
        union!(used, local_used)
        return true
    end
    # A 0.2 `stan_add(x, y)` / `stan_sub(x, y)` call matching Julia's `+`/`.+`
    # or `-`/`.-` (including a left-folded n-ary `+` kept undotted in 0.3).
    if Meta.isexpr(s, :call, 3) && s.args[1] isa Symbol && haskey(stan_ops, s.args[1])
        fn = s.args[1]
        op = stan_ops[fn]
        dot_op = op === :+ ? :.+ : :.-
        if Meta.isexpr(c, :call, 3) && c.args[1] in (op, dot_op)
            local_used = Set{Symbol}((fn,))
            if _rk_equivalent_emitted_expr(s.args[2], c.args[2], stan_ops, local_used) &&
                    _rk_equivalent_emitted_expr(s.args[3], c.args[3], stan_ops, local_used)
                union!(used, local_used)
                return true
            end
        elseif op === :+ && Meta.isexpr(c, :call) && length(c.args) >= 4 && c.args[1] === :+
            folded = foldl((l, r) -> Expr(:call, :+, l, r), c.args[2:end])
            return _rk_equivalent_emitted_expr(s, folded, stan_ops, used)
        end
        return false
    end
    # A 0.2 n-ary `.+(a, b, c, ...)` or `.*(a, b, c, ...)` (emitted from
    # undotted `a + b + c` / `a * b * c`) matching left-nested `(a .+ b) .+ c`
    # or `(a .* b) .* c` in 0.3.
    if Meta.isexpr(s, :call) && length(s.args) >= 4 && s.args[1] in (:.+, :.*)
        dot_op = s.args[1]
        plain_op = dot_op === :.+ ? :+ : :*
        operands = _rk_peel_left_spine(c, plain_op, dot_op, length(s.args) - 1)
        if operands !== nothing
            local_used = Set{Symbol}()
            if all(i -> _rk_equivalent_emitted_expr(s.args[i + 1], operands[i],
                    stan_ops, local_used), eachindex(operands))
                union!(used, local_used)
                return true
            end
        end
    end
    s.head === c.head && length(s.args) == length(c.args) || return false
    local_used = Set{Symbol}()
    if all(i -> _rk_equivalent_emitted_expr(s.args[i], c.args[i], stan_ops, local_used),
            eachindex(s.args))
        union!(used, local_used)
        return true
    end
    false
end

# A labelled plate's observation of one response array per cell as BRM wrote it
# before 0.2.416, looping over the response (`@plate for i = eachindex(y)`), read
# as `_rk_observation_statement` writes it: looping over the plate's cell column
# (`eachindex(subject)`), which a design without the response still holds. A
# fit holds one response array per cell, so both loops visit the same cells and
# the statement computes what it did. A stored statement is read this way only
# when it is, apart from that loop, the statement `emitted` holds.
function _rk_cell_looped_observations(stored::Vector{String}, emitted::_RKEmittedProgram)
    reads = Dict{String,String}()
    for statement in emitted.main.args
        earlier = _rk_response_looped_observation(statement)
        earlier === nothing ||
            (reads[_rk_statement_text(earlier)] = _rk_statement_text(statement))
    end
    isempty(reads) ? stored : String[get(reads, statement, statement) for statement in stored]
end

# An emitted observation plate (`@plate for i = eachindex(axis); y[i] .~ law; end`)
# with its loop over the response `y`. `nothing` for any other statement, and
# for a plate that loops over its response already.
function _rk_response_looped_observation(statement)
    plate = _brm_undoc(statement)
    body = _rk_plate_body(plate)
    body !== nothing && length(body) == 1 || return nothing
    loop = last(plate.args)
    range, observed = first(loop.args), only(body)
    Meta.isexpr(range, :(=), 2) && Meta.isexpr(range.args[2], :call, 2) &&
        range.args[2].args[1] === :eachindex || return nothing
    index, axis = range.args[1], range.args[2].args[2]
    Meta.isexpr(observed, :call, 3) && observed.args[1] in (:~, :.~) || return nothing
    response = observed.args[2]
    Meta.isexpr(response, :ref, 2) && response.args[1] isa Symbol &&
        response.args[2] === index && response.args[1] !== axis || return nothing
    Expr(:macrocall, plate.args[1:end-1]..., Expr(:for,
        Expr(:(=), index, Expr(:call, :eachindex, response.args[1])), last(loop.args)))
end

# The program's text no longer holds its generated inputs (a literal `lkj_eta`, a
# known correlation factor, a factor's fitted levels), so a frozen replay
# compares them beside it.
# A component's generated prior inputs become columns in the calling
# program. Take their values from the actual plans, including assignments
# passed through another call. Each member has its own fitted position.
# Follow formal arguments back to raw names for the design binder. A local
# computation or an individual member has no such column in the outer model.
function _rk_checked_prior_arrays!(inputs, plan, path="", callers=Any[])
    for entry in values(_rk_regression(plan).prior_reads)
        entry.checked || continue
        column = entry.source
        for names in Iterators.reverse(callers)
            column = names === nothing ? nothing : get(names, column, nothing)
            column === nothing && break
        end
        push!(inputs, (; path, source=entry.source, column, value=entry.value))
    end
    plan isa _RKValuePlan || return inputs
    for assignment in _brm_statements(plan.assignments)
        if assignment isa _RKPreparedSubmodelAssignment
            assignment.component === nothing && continue
            push!(callers, assignment.component.inputs)
            _rk_checked_prior_arrays!(inputs, assignment.component.plan,
                string(path, assignment.name, "."), callers)
            pop!(callers)
        elseif assignment isa _RKPreparedKernelAssignment
            for statement in assignment.body
                _rk_is_cell_component(statement) || continue
                members = _rk_prepared_cell_component(statement).plans
                push!(callers, nothing)
                for (i, member) in enumerate(members)
                    prefix = string(path, assignment.name, ".", first(statement.args), ".", i, ".")
                    _rk_checked_prior_arrays!(inputs, member, prefix, callers)
                end
                pop!(callers)
            end
        end
    end
    inputs
end

# A record's scalar fields reach the program through the columns of a
# plate. Use the complete program's prior reads. A field can supply a prior
# inside the member or through its return in the calling model.
function _rk_checked_prior_inputs(plan, emitted, reads=nothing)
    inputs = _rk_checked_prior_arrays!(NamedTuple[], plan)
    for kernel in _rk_plan_kernels(plan), axis in values(kernel.columns)
        axis isa _BRMCollectionAxis && length(axis.path) == 2 &&
            first(axis.path) === kernel.name || continue
        reads === nothing && (reads = _rk_prior_reads(emitted,
            _rk_data_response_names(plan), _rk_placeholder_names(plan)))
        for port in values(axis.ports)
            port.column in reads || continue
            column = kernel.columns[port.column]
            all(x -> x isa Real, column) || continue
            for (i, x) in enumerate(column)
                # Record order is the fit's key order. Preserve numbers that
                # cannot be represented exactly as Float64.
                numeric = Float64(x)
                value = isequal(x, numeric) ? numeric : x
                path = string(kernel.name, ".", last(axis.path), ".", i, ".")
                push!(inputs, (; path, source=port.formal, column=nothing, value))
            end
        end
    end
    inputs
end

function _rk_generated_statements(plan, emitted, reads=nothing)
    lines = String["input: $name = $(repr(value))"
        for (name, value) in sort!(collect(_rk_generated_inputs(plan)); by=first)]
    members = String[]
    for entry in _rk_checked_prior_inputs(plan, emitted, reads)
        isempty(entry.path) && continue  # root inputs are already in lines
        push!(members, "component prior input: $(entry.path)$(entry.source) = $(repr(entry.value))")
    end
    append!(lines, sort!(members))
end
_rk_replay_statements(emitted, plan) =
    vcat(_rk_program_statements(emitted), _rk_generated_statements(plan, emitted))

# What identifies a fit's model, for a checkpoint, a carried posterior or a
# filter that holds on to it: the program, its generated inputs and the numbers
# its priors read by name. A number only an observation reads is the data's.
function _rk_identity_statements(rk)
    emitted = _rk_retained_program(rk)
    scalars = _rk_fitted_scalars(rk)
    reads = _rk_prior_reads(emitted, _rk_data_response_names(rk.plan), _rk_placeholder_names(rk.plan))
    vcat(_rk_identity_program(emitted, rk.plan), _rk_generated_statements(rk.plan, emitted, reads),
        String["prior input: $name = $(repr(scalars[name]))"
            for name in sort!(collect(intersect(reads, keys(scalars))))])
end

# Where two programs first differ: one past the shorter when it opens the other.
_rk_first_program_difference(fitted, replay) =
    something(findfirst(i -> i > length(replay) || fitted[i] != replay[i],
        eachindex(fitted)), length(fitted) + 1)

# `exported`: `fitted` is a fitted state's stored program, which a BRM that
# emits the model differently also explains.
function _rk_check_replay_program(fitted::Vector{String}, replay::Vector{String}; prefix,
        exported=false, state_version::Union{Nothing,VersionNumber}=nothing)
    fitted == replay && return nothing
    k = _rk_first_program_difference(fitted, replay)
    fitted_line = get(fitted, k, "(end of program)")
    replay_line = get(replay, k, "(end of program)")
    difference = "First difference:\n" *
        "  fitted: $fitted_line\n" *
        "  replay: $replay_line\n"
    # An older file can also omit an unused named return before the
    # changed input. Keep the first mismatch and show the prior as well.
    current_ver = pkgversion(@__MODULE__)
    if exported
        prior = startswith("component prior input: ")
        stored, current = filter(prior, fitted), filter(prior, replay)
        if stored != current && !occursin("component prior input: ", difference)
            j = _rk_first_program_difference(stored, current)
            difference *= "First difference in component prior inputs:\n" *
                "  fitted: $(get(stored, j, "(none)"))\n" *
                "  replay: $(get(current, j, "(none)"))\n"
        end
        if length(stored) < length(current)
            summary = current_ver === nothing ?
                "The saved fit lacks a component prior input required by this version and must be exported again." :
                "The saved fit lacks a component prior input required by BayesianRegressionModels $current_ver and must be exported again."
            message = "$prefix: the saved program lacks a component prior input. " *
                "BRM cannot verify the prior from the new data. " * difference *
                "Export the state again from the original fit with this version " *
                "(`brm_fitted_state`), or refit if that fit is unavailable."
            _brm_replay_error(:version_mismatch, summary, message;
                fitted=fitted_line, replay=replay_line, detail=chomp(difference), state_version)
        end
        code_same = filter(!_rk_is_program_input_line, fitted) ==
                    filter(!_rk_is_program_input_line, replay)
        inputs_only_values = code_same &&
            map(_rk_program_input_key, filter(_rk_is_program_input_line, fitted)) ==
            map(_rk_program_input_key, filter(_rk_is_program_input_line, replay))
        same_version = state_version !== nothing && current_ver !== nothing &&
                       state_version == current_ver
        other_version = state_version !== nothing && current_ver !== nothing &&
                        state_version != current_ver
        reason, summary = if inputs_only_values
            (:data_mismatch,
             "The new data changes a prior or generated input of the fitted model, so its preprocessing cannot be frozen.")
        elseif same_version
            (:data_mismatch,
             "The new data changes the fitted RK program, so its preprocessing cannot be frozen.")
        elseif other_version
            (:version_mismatch,
             "The fitted state was exported by BayesianRegressionModels $state_version and cannot be replayed by this version ($current_ver).")
        else
            (:program_mismatch,
             current_ver === nothing ?
                 "The new data changes the fitted RK program, or the fitted state was exported by another BayesianRegressionModels version." :
                 "The new data changes the fitted RK program, or the fitted state was exported by another BayesianRegressionModels version than this one ($current_ver).")
        end
        message = "$prefix: the new data changes the fitted RK program, or the " *
            "fitted state was exported by a BayesianRegressionModels version that emits " *
            "this model differently from this one ($current_ver), so its " *
            "preprocessing cannot be frozen. " * difference *
            "Check that the new data keeps the fitted levels and column types. If it " *
            "does, export the state again from the fit with this version (`brm_fitted_state`). " *
            "If CHANGELOG.md asks to refit this model since the version that fitted it, refit " *
            "it instead: the fit's draws are of another model."
        _brm_replay_error(reason, summary, message;
            fitted=fitted_line, replay=replay_line, detail=chomp(difference), state_version)
    end
    summary = "The new data changes the fitted RK program, so its preprocessing cannot be frozen."
    message = "$prefix: the new data changes the fitted RK program, so its " *
        "preprocessing cannot be frozen. " * difference *
        "Check that the new data keeps the fitted levels and column types, or " *
        "rebuild with `freeze_constants=false`."
    _brm_replay_error(:data_mismatch, summary, message;
        fitted=fitted_line, replay=replay_line, detail=chomp(difference), state_version)
end

"""
    rk_bound_data(rk::RKBRMI) -> NamedTuple

The bound inputs of `rk`'s executable graph for its own data: pass them as
`bound=` to `ReactiveKernels.prepare(rk.model.spec; have=(:unconstrained,
keys(bound)...), want, bound)`. For [`reprocess`](@ref)'d backends these are
the new data's inputs with the training preprocessing frozen. They are
the columns of [`rk_bound_plan`](@ref)`(rk)`, then each function the program
captures, under an internal name. On a `resample_groups` replay they
bind the design's levels of the resampled groupings, so they pack the replay's
own coordinates, not the fit's; the inputs of a cut at a draw of the fit come
from [`rk_design_binder`](@ref). Implemented by the ReactiveKernels package
extension.

    rk_bound_data(rk::RKBRMI, source::ReactiveKernels.JAXSource) -> NamedTuple

The inputs of the Python/JAX module emitted by
`jax_source(rk.model, rk_bound_plan(rk))`, under exactly the names its
`prepare_data` takes. Pass the returned fields to `prepare_data` by name.
This includes scalar data and constants under their authored names, even when
the native graph binds them under internal names, and the values of data-only
definitions the module cannot translate. Values come from the current binding,
so a frozen replay keeps its fitted preprocessing and a fresh replay refits it.
Inputs and returned values must be treated as read-only.

The one-argument method returns the native graph's inputs; use this two-argument
method to collect inputs for the emitted module.
"""
function rk_bound_data end

# The data among `rk_bound_data(rk)`, without the functions the program
# captures. Identities hash those by what they compute, as `callables`.
function _rk_data_inputs end

# The identity of the density a backend binds: its emitted program and
# callables, its complete bound inputs (data and frozen preprocessing, not a
# truncated display or just their shapes) and its packed coordinate names,
# hashed under `tag`. SMC checkpoints identify their bindings with
# `tag="brm-smc-v1"`, SVI optimizer checkpoints with `tag="brm-svi-v1"`.
# A generated function enters through what it computes (src/callable_identity.jl).
# Data enter by value: two equal columns read alike, one array or two.
# Older checkpoints hold other formulas (`_brm_rk_is_binding`): `by_value=false` told
# the two apart, and `stable=false`, older still, also hashed a generated
# function's name.
function _brm_rk_binding_identity(rk, tag; stable=true, by_value=stable)
    emitted = _rk_retained_program(rk)
    data = _rk_identity_data(rk)
    io = IOBuffer()
    (by_value ? _brm_serialize_values : serialize)(io, (format=1,
        program=_rk_identity_program(emitted, rk.plan),
        callables=stable ? _brm_stable_bindings(emitted.bindings) : emitted.bindings,
        data=stable ? map(_brm_stable_value, data) : data,
        coordinates=_rk_bound_coordinate_names(rk)))
    "$tag:" * bytes2hex(sha256(take!(io)))
end

# Whether `id` is `rk`'s identity under `tag`, by today's formula or an older one.
_brm_rk_is_binding(rk, tag, id) = any(formula -> _brm_rk_binding_identity(rk, tag; formula...) == id,
    ((;), (; by_value=false), (; stable=false)))

# The same identity by component, callables by name and data by column, so a
# difference can be named. Format 2 (0.2.228) digests the program without its
# macro calls' places; parts without `format` hold the digest with them.
# A model copies each row of a ragged column. Through 0.3.166 it read the caller's
# rows, and a digest told rows that are one array from equal ones:
# `data_as_one` holds the digests of the columns whose equal rows would read so.
function _brm_rk_binding_parts(rk)
    emitted = _rk_retained_program(rk)
    digests(entries, digest=_brm_value_digest) = Pair{Symbol,String}[
        name => digest(_brm_stable_value(value)) for (name, value) in entries]
    data = digests(pairs(_rk_identity_data(rk)))
    (; format=2, program=_brm_value_digest(_rk_identity_program(emitted, rk.plan)),
       callables=digests(emitted.bindings),
       data, data_as_one=setdiff(digests(pairs(_rk_identity_data(rk)), _brm_equal_value_digest), data),
       coordinates=_brm_value_digest(_rk_bound_coordinate_names(rk)))
end

function _brm_rk_binding_differences(current, saved)
    named(label, a, b) = (names = unique!(sort!(first.(symdiff(a, b))));
        isempty(names) ? String[] : ["$label ($(join(names, ", ")))"])
    as_one = intersect(get(current, :data_as_one, Pair{Symbol,String}[]), saved.data)
    data = [filter(entry -> !(first(entry) in first.(as_one)), current.data); as_one]
    String[(current.program == saved.program ? String[] : ["its emitted program"])...,
        named("its callables", current.callables, saved.callables)...,
        named("its bound data or frozen preprocessing", data, saved.data)...,
        (current.coordinates == saved.coordinates ? String[] : ["its packed coordinates"])...]
end

"""
    rk_bound_plan(rk::RKBRMI) -> ReactiveKernelsPPL.StructuralPlan

The RKPPL binding of `rk`'s program to its own data: the bound plan every query
of `rk` evaluates on `rk.model`. For a [`reprocess`](@ref)'d backend it binds the
new data, with the training preprocessing frozen and the responses the data
omit left absent. `(rk.model, rk_bound_plan(rk))` is the `(built, plan)` pair
RKPPL's queries take (rkppl-use §14), so each of them applies to `rk` as
documented there. Posterior-predictive draws on a new design, for example:

```julia
replay = reprocess(rk, design; resample_groups=[:subject])
targets = predictive_targets(replay.model, rk_bound_plan(replay))
# WANT predictive_node(replay.model) in a cut over replay.model.spec, then
draws = predictive_draws(value, targets, rng)
```

Without `resample_groups`, `prepare_predictive(replay.model, rk_bound_plan(replay))`
draws the whole model at a draw `u` of the fit. Every query of `rk` reads this
one plan: read it, never mutate it. Implemented by the ReactiveKernels package
extension.
"""
function rk_bound_plan end
