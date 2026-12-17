# An `hsgp` term's program: two statements and graphs for any number of axes.
#
#     season_cos_basis = brm_hsgp_fixed_centered_basis_fit(hcat(east_fit, north_fit),
#         season_cos_modes_fit, season_cos_center_fit, season_cos_width_fit)
#     season_cos ~ brm_hsgp_centered_effect(hcat(east, north), season_cos_basis)
#
# `<id>_basis` is the one value the term fits from its fit-role inputs: a tuple
# that opens with the basis counts, centers and half-widths per axis
# (`_RK_HSGP_BASIS_SLOTS`) and continues with whatever else its variant fits
# (a clamped term's observed range, an anchor, the projection of
# `orthogonal_to=`). It reads fit-role inputs alone, so it is a fitted value of
# the program like any other: `brm_fitted_state` exports it and a frozen replay
# binds it. The term's submodel reads its sizes and its length-scale floor
# from it before it draws, and its value graph composes the basis at the rows
# from the axes and the fitted basis, so the basis matrix is a value of the
# posterior's graph, as with the older spelling. A tuple is no bound column: a
# binding holds the term's fit-role inputs, and preparation folds the fitted
# basis from them once per binding. A replay of a fitted state and a design
# binder bind it by value instead (`_rk_design_frozen`).
#
# Every graph is written once for any number of axes. A term's axes arrive as
# one matrix, one column per axis (a one-axis term passes its axis as it is),
# and the per-axis sizes and settings are vectors. A variant that differs in
# structure has a name that says how (`_rk_hsgp_basis_words`).
#
# The spelling through BRM 0.2.440 (`_rk_ast_term_hsgp`, src/rk_values.jl, over
# the graphs of src/rk_hsgp_graph.jl) wrote five statements per term and one
# copy of each graph per number of axes. It is emitted for replay only
# (`_rk_legacy_smooth`): it is how an older fitted state's program is
# recognised (`_rk_checked_fitted_state`).

# Where each piece sits at the head of a term's fitted basis.
const _RK_HSGP_BASIS_SLOTS = (modes=1, center=2, width=3)

# A graph's name from the words that say what it is. The emission module
# imports some of BRM's own helpers by name (`_RK_SOURCE_IMPORTS`), which a
# definition cannot take.
function _rk_hsgp_name(parts...)
    name = join(filter(!isempty, collect(String, parts)), "_")
    Symbol(name) in _RK_SOURCE_IMPORTS.BayesianRegressionModels && error(
        "RK backend: internal: `$name` names both an emitted graph and an imported helper")
    name
end

_rk_hsgp_plate(range, index::Symbol, body) = _rk_ast_graph_plate([range], [index], body)

# A term's axes as one graph argument: the axis itself, or one column per axis.
_rk_hsgp_axes_value(columns) = length(columns) == 1 ? only(columns) :
    Expr(:call, :hcat, columns...)

# What decides the shape of a term's graphs.
function _rk_hsgp_variant(term)
    options = term.options
    periodic = get(options, :cov, :exp_quad) === :periodic
    fitted = !periodic && _rk_hsgp_fitted(term)
    selection = get(options, :selection, nothing)
    (; periodic, fitted,
        # A Matérn term (decision 0l5dowx) shares the squared-exponential basis
        # and reads its kernel's constants, `spectrum`, beside it.
        matern=_brm_hsgp_matern(get(options, :cov, :exp_quad)) || selection !== nothing,
        # A kernel chosen by data (`cov = cov_by(…)`, decision 0a7g2lw) reads the
        # selected kernel's column of its kernel table as `spectrum`, whose
        # fourth entry is the kernel's family. One that lists `:periodic`
        # (`cyclic`) fits the sine interval and holds the period too, and its
        # basis is the periodic or the sine one by that family.
        selected=selection !== nothing,
        cyclic=selection !== nothing && selection.cyclic,
        # A basis whose size may be zero (`k = 0`, or `k` from data) is built by
        # graphs that admit an empty basis; others keep the graphs they had.
        empty=get(options, :empty_basis, false),
        fixed=!periodic && options.fixed_fits !== nothing,
        masked=_rk_hsgp_mask(term) !== nothing,
        # A fixed domain with nothing to fit has no observed range to clamp to.
        clamped=fitted && _rk_hsgp_clamped(options),
        anchored=get(options, :anchor, nothing) !== nothing,
        orthogonal=periodic ? nothing : _rk_hsgp_orthogonal(options),
        by_level=!periodic && _rk_hsgp_level_projected(options),
        latent=!periodic && options.latent,
        scalar=_rk_hsgp_length_axes(term) == 1)
end

# The words that name a basis variant, in the order its graphs apply them.
function _rk_hsgp_basis_words(v)
    words = String[]
    v.cyclic && push!(words, "with_periodic")
    v.latent && push!(words, "latent")
    v.masked && push!(words, "masked")
    v.clamped && push!(words, "clamped")
    v.anchored && push!(words, "anchored")
    v.orthogonal === :intercept && push!(words, "centered")
    v.orthogonal === :linear && push!(words, "detrended")
    v.orthogonal === :groups && push!(words, "group_projected")
    v.by_level && push!(words, "by_level")
    words
end

# The term's statements, the sampled locals of a grouped or hyper-predicted
# term (`nothing` for an ungrouped one), and where its half-widths are held
# (`nothing` for a periodic term): the main-block name of the fit vector in the
# older spelling, `basis => slot` here.
function _rk_ast_value_hsgp(definitions, term, taken, bindings; collection_cell=false,
        laws=nothing)
    # A spatial × periodic term (src/rk_space_periodic.jl) keeps the statements
    # and the names it was introduced with in 0.2.430, in both spellings.
    get(term.options, :cov, :exp_quad) === :space_periodic &&
        return _rk_ast_value_space_periodic_hsgp(definitions, term, taken, bindings)
    _rk_legacy_smooth() &&
        return _rk_ast_term_hsgp(definitions, term, taken, bindings; collection_cell)
    options = term.options
    id = options.id
    v = _rk_hsgp_variant(term)
    first_new = length(definitions) + 1
    before = copy(taken)
    # The term is first written flat, its basis and floor as statements beside
    # its draw, which is the form the effect emitters share with every caller.
    statements = Expr[]
    basis = _rk_ast_hsgp_basis_fit!(definitions, statements, term, taken, v)
    # The kernel constants the weights and floor read: a Matérn term's input, or
    # the column of a kernel chosen by data that its code selects.
    spectrum = v.selected ? _rk_ast_hsgp_kernel_spectrum!(definitions, statements, term,
        taken) : get(options, :spectrum_input, nothing)
    # One weight per basis function. A squared-exponential term sizes them by
    # its fitted basis counts, which are data whatever its axes are (the basis
    # of a model-derived axis is a value of the draw). A periodic term sizes
    # them by its harmonics; a record member's submodel is called per cell,
    # where a size is written `1:n`.
    if v.periodic
        # A periodic basis is prepared from the axis alone: a value of the
        # submodel, with its harmonics. The uniform-grid path defers basis
        # evaluation to the value graph so uniform grids never materialize an
        # n × 2K matrix. `_rk_dense_hsgp()` keeps the dense spelling for
        # saved fitted-state recognition.
        extent = collection_cell ? :(1:size(omega2, 1)) : :(axes(omega2, 1))
        if _rk_dense_hsgp()
            PHI = _rk_ast_fresh_name(string(id, "_PHI"), taken)
            omega2 = _rk_ast_fresh_name(string(id, "_omega2"), taken)
            entry, _, actuals = _rk_ast_hsgp_basis_matrix!(definitions, term, taken, v, basis)
            push!(statements, Expr(:(=), Expr(:tuple, PHI, omega2), Expr(:call, entry, actuals...)))
            inputs = Pair{Symbol,Any}[:PHI => PHI, :omega2 => omega2]
        else
            omega2 = _rk_ast_fresh_name(string(id, "_omega2"), taken)
            freq_entry = _rk_ast_hsgp_periodic_frequencies!(definitions, taken)
            push!(statements, Expr(:(=), omega2, Expr(:call, freq_entry, basis)))
            inputs = Pair{Symbol,Any}[:axis => only(term.columns)]
            v.masked && push!(inputs, :mask => _rk_hsgp_mask(term))
            push!(inputs, :basis => basis, :omega2 => omega2)
        end
    else
        # A squared-exponential effect takes its axes and its fitted basis; its
        # value graph composes the basis at the rows, so the basis matrix is a
        # value of the posterior's graph and the fitted basis one of its inputs.
        modes = _rk_ast_fresh_name(string(id, "_modes"), taken)
        push!(statements, Expr(:(=), modes, Expr(:ref, basis, _RK_HSGP_BASIS_SLOTS.modes)))
        extent = :(1:prod($modes))
        if v.cyclic
            # `2k` periodic weights or `k` sine ones, by the selected kernel.
            count = _rk_ast_fresh_name(string(id, "_weights"), taken)
            push!(statements, Expr(:(=), count, Expr(:call,
                _rk_ast_hsgp_kernel_weight_count!(definitions, taken), modes, spectrum)))
            extent = :(1:$count)
        end
        inputs = Pair{Symbol,Any}[:X => _rk_hsgp_axes_value(term.columns)]
        v.masked && push!(inputs, :mask => _rk_hsgp_mask(term))
        push!(inputs, :basis => basis)
        v.orthogonal === :groups && push!(inputs,
            :projection_groups => Expr(:tuple, options.projection_sources...))
        v.matern && push!(inputs, :spectrum => spectrum)
    end
    hyper_plans = get(options, :hyper_plans, ())
    # The length-scale floor exists only where a prior or hyper-predictor reads it.
    floor_read = options.rho_truncated || get(options, :rho_floor_named, false) ||
        any(p -> p.hyper === :length_scale, hyper_plans)
    floors = floor_read ?
        _rk_ast_hsgp_rho_floor!(definitions, statements, term, taken, v, basis, bindings;
            spectrum) :
        nothing
    words = _rk_hsgp_basis_words(v)
    locals = nothing
    level_fits = Expr[]
    if haskey(options, :group_index) || !isempty(hyper_plans)
        call, locals = _rk_ast_hsgp_grouped(definitions, level_fits, term, inputs, floors, extent,
            taken, bindings; reads=Any[term.columns..., _rk_hsgp_mask_actuals(term)...],
            laws=_rk_states_law(laws, "brm_grouped_hsgp") ? laws : nothing)
        push!(statements, Expr(:call, :~, id, call))
        base = _rk_hsgp_name("brm_grouped", v.periodic ? "periodic" : "",
            _rk_hsgp_kernel_word(v), "hsgp", words...)
    else
        axes = _rk_hsgp_length_axes(term)
        rho_priors = [_rk_ast_hsgp_rho_prior(options, floors, axes == 1 ? nothing : j,
            bindings, taken) for j in 1:axes]
        sigma_prior = _rk_ast_positive_prior(options.sigma_prior, bindings, taken)
        # `at=` reads the finished field at the observation rows, and
        # `multiply=` scales those rows: both act on the term's value.
        at = get(options, :at, nothing)
        multiply = get(options, :multiply, nothing)
        law = _rk_states_law(laws, "brm_hsgp_effect")
        scales, value = _rk_ast_hsgp_spectral!(definitions, term, taken,
            [a => a for a in first.(inputs)], :sigma, axes == 1 ? :rho_iso : :rho,
            law ? :beta : :beta_raw, :spectral_scale, bindings; at, multiply, prescaled=law)
        component_inputs = copy(inputs)
        at === nothing || push!(component_inputs, :row_index => at)
        multiply === nothing || push!(component_inputs, :multiplier => multiply)
        _rk_ast_hsgp_component!(definitions, statements, taken, id, component_inputs, floors,
            rho_priors, sigma_prior, value, extent; scales, truncated=options.rho_truncated,
            laws=law ? laws : nothing)
        base = _rk_hsgp_name("brm", v.periodic ? "periodic" : "", _rk_hsgp_kernel_word(v),
            "hsgp", words...,
            v.scalar ? "" : "anisotropic", "effect", at === nothing ? "" : "at_rows",
            multiply === nothing ? "" : "multiplied")
    end
    statements = _rk_ast_enclose_hsgp!(definitions, taken, statements, first_new, id, base;
        cell=collection_cell, laws, extra_fitted=level_fits)
    # The flat form minted names for values this program does not hold.
    held = _rk_source_symbols!(Set{Symbol}(), Any[statements..., definitions[first_new:end]...])
    setdiff!(taken, setdiff(setdiff(taken, before), held))
    statements, locals, v.periodic ? nothing : basis => _RK_HSGP_BASIS_SLOTS.width
end

# The word a graph's name takes for the kernel it weights by: `matern` for a
# Matérn term, `chosen` for a kernel chosen by data, none for exp-quad.
_rk_hsgp_kernel_word(v) = v.selected ? "chosen" : v.matern ? "matern" : ""

# `<id>_spectrum = brm_hsgp_kernel_spectrum(<id>_kernels, <id>_kernel)`: the
# column of the term's kernel table (`_rk_plan_hsgp_kernels!`) its code selects.
# Returns the name.
function _rk_ast_hsgp_kernel_spectrum!(definitions, statements, term, taken)
    options = term.options
    # The column is picked by a 0/1 weight per column, so the code may arrive
    # as an integer or a float on every backend.
    body = Base.remove_linenums!(quote
        picks = ReactiveKernels.plate(1:size(kernels, 2)) do j
            return j == kernel[1] ? 1.0 : 0.0
        end
        spectrum = kernels * picks
        return spectrum
    end)
    doc = @_rk_definition_doc """
        The constants of the kernel an HSGP term's code selects: column `kernel[1]` of
        `kernels`, one column per listed kernel holding its Matérn smoothness `nu`, the log
        constant of its spectral density, its length-scale floor factor and its family
        (1 squared exponential, 2 Matérn, 3 periodic)."""
    entry = _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_kernel_spectrum",
        Any[:kernels, :kernel], body; kernel=true, doc)
    name = _rk_ast_fresh_name(string(options.id, "_spectrum"), taken)
    push!(statements, Expr(:(=), name, Expr(:call, entry, options.spectrum_input,
        options.kernel_input)))
    name
end

# The number of weights of a term whose kernel may be periodic: `2k` for the
# periodic kernel's cosines and sines, `k` for a sine basis.
function _rk_ast_hsgp_kernel_weight_count!(definitions, taken)
    body = Base.remove_linenums!(quote
        count = spectrum[4] == 3 ? 2 * modes[1] : prod(modes)
        return count
    end)
    doc = @_rk_definition_doc """
        How many basis weights an HSGP term whose kernel may be periodic has: `2k` cosines
        and sines for the periodic kernel (`spectrum[4] == 3`), `k` sine functions
        otherwise."""
    _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_kernel_weight_count",
        Any[:modes, :spectrum], body; kernel=true, doc)
end

# -- The fitted basis ---------------------------------------------------------

# `<id>_basis = <fit>(...)`: what the term takes from its fit-role axes and its
# settings. Returns the name.
function _rk_ast_hsgp_basis_fit!(definitions, statements, term, taken, v)
    options = term.options
    inputs = options.inputs
    formals, actuals = Any[], Any[]
    argument!(formal, actual) = (push!(formals, formal); push!(actuals, actual))
    body = Expr(:block)
    if v.periodic
        argument!(:modes, options.modes)
        argument!(:period, inputs.period)
        v.anchored && argument!(:anchor, inputs.anchor)
        doc = @_rk_definition_doc """
            What a periodic HSGP term keeps from its settings.

            Returns `(modes, period$(v.anchored ? ", anchor" : ""))`: the number of harmonics, the
            period$(v.anchored ? " and the anchor the term vanishes at" : ""), each as a one-element vector."""
        push!(body.args, Expr(:return, Expr(:tuple, formals...)))
        name = _rk_hsgp_name("brm_hsgp_periodic", v.anchored ? "anchored" : "", "settings")
    else
        name, doc = _rk_ast_hsgp_basis_fit_body!(definitions, taken, body, term, v, argument!)
    end
    entry = _rk_ast_shared_definition!(definitions, taken, name, formals, body; kernel=true, doc)
    basis = _rk_ast_fresh_name(string(options.id, "_basis"), taken)
    push!(statements, Expr(:(=), basis, Expr(:call, entry, actuals...)))
    basis
end

function _rk_ast_hsgp_basis_fit_body!(definitions, taken, body, term, v, argument!)
    options = term.options
    inputs = options.inputs
    if v.fitted
        argument!(:X_fit, _rk_hsgp_axes_value(_rk_hsgp_fit_axes(term)))
        v.masked && argument!(:mask_fit, options.fit_mask)
        v.by_level && argument!(:group_fit, options.fit_group_index)
        v.orthogonal === :groups && argument!(:projection_groups_fit,
            Expr(:tuple, options.projection_fit_sources...))
    end
    argument!(:modes, options.modes)
    if v.fixed
        argument!(:center, inputs.center)
        argument!(:width, inputs.width)
    else
        v.fitted || error("RK backend: internal: `hsgp` term `$(options.id)` has " *
            "neither a fixed domain nor fit-role axes")
        argument!(:boundary, inputs.boundary)
    end
    v.anchored && argument!(:anchor, inputs.anchor)
    v.cyclic && argument!(:period, inputs.period)
    pieces = Any[:modes, :center, :width]
    held = ["the basis counts", "centers", "half-widths"]
    if v.cyclic
        push!(pieces, :period)
        push!(held, "the periodic kernel's period")
    end
    if !v.fixed
        # Each axis's interval: its mean over the fit rows (the masked ones) and
        # the largest deviation from it, widened to contain an anchor and
        # scaled by the axis's boundary factor: the law of `_brm_fit_hsgp`.
        cell = Expr(:block, :(x = X_fit[:, j]),
            v.masked ? :(middle = sum(x .* mask_fit) / sum(mask_fit)) :
                :(middle = sum(x) / length(x)),
            v.masked ? :(reach = maximum(abs.(x .- middle) .* mask_fit)) :
                :(reach = maximum(abs.(x .- middle))))
        reach = :reach
        if v.anchored
            push!(cell.args, :(anchored_reach = max(reach, abs(anchor[j] - middle))))
            reach = :anchored_reach
        end
        push!(cell.args, :(return [middle, boundary[j] * $reach]))
        push!(body.args,
            :(intervals = $(_rk_hsgp_plate(:(1:size(X_fit, 2)), :j, cell))),
            :(interval = stack(intervals; dims=1)),
            :(center = interval[:, 1]), :(width = interval[:, 2]))
    end
    if v.clamped
        cell = v.masked ? Expr(:block, :(x = X_fit[:, j]),
                :(return [minimum(ifelse.(mask_fit .> 0, x, Inf)),
                    maximum(ifelse.(mask_fit .> 0, x, -Inf))])) :
            Expr(:block, :(x = X_fit[:, j]), :(return [minimum(x), maximum(x)]))
        push!(body.args,
            :(ranges = $(_rk_hsgp_plate(:(1:size(X_fit, 2)), :j, cell))),
            :(range = stack(ranges; dims=1)),
            :(lower = range[:, 1]), :(upper = range[:, 2]))
        push!(pieces, :lower, :upper)
        push!(held, "observed lower and upper bounds")
    end
    if v.anchored
        push!(pieces, :anchor)
        push!(held, "anchor")
    end
    if v.orthogonal !== nothing && v.fitted
        # The projection is fitted on the basis at the fit rows, as the rows'
        # basis is evaluated (clamped, and zero outside a mask). On one-axis
        # data terms, `:intercept` and `:linear` projections use the adjoint
        # CZT when the fit axis lies on a uniform grid, avoiding an n_fit × B
        # matrix while returning the exact same fitted tuple.
        one_axis_proj = !_rk_dense_hsgp() && length(term.columns) == 1 && !v.latent &&
            v.orthogonal in (:intercept, :linear)
        if one_axis_proj
            at = v.clamped ? :(clamp.(Float64.(X_fit), lower[1], upper[1])) : :(Float64.(X_fit))
            append!(pieces, _rk_ast_hsgp_uniform_projection_fit!(definitions, taken, body, v, at))
        else
            raw = _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=false, v.empty)
            at = v.clamped ? :(clamp.(X_fit, transpose(lower), transpose(upper))) : :X_fit
            fit_basis = v.masked ? :fit_basis : :fit_raw
            push!(body.args, :((fit_raw, omega2) = $raw($at, modes, center, width)))
            v.masked && push!(body.args, :(fit_basis = mask_fit .* fit_raw))
            append!(pieces, _rk_ast_hsgp_projection_fit!(body, v, fit_basis))
        end
        push!(held, v.orthogonal === :intercept ?
            "the basis columns' means$(v.by_level ? " per level" : "")" :
            v.orthogonal === :groups ? "the grouping factors' fitted levels and joint projection coefficients" :
            "the axis mean and the basis columns' means and slopes on the axis$(v.by_level ? ", per level" : "")")
    end
    push!(body.args, Expr(:return, Expr(:tuple, pieces...)))
    # Its name says what it fits: a mask and a projection only where it has
    # fit rows for them.
    words = filter(word -> !(word == "latent") &&
        (v.fitted || word in ("anchored", "with_periodic")), _rk_hsgp_basis_words(v))
    nothing_fitted = v.fixed && !v.fitted
    name = _rk_hsgp_name("brm_hsgp", v.fixed ? "fixed" : "", words...,
        nothing_fitted ? "basis" : "basis_fit")
    doc = @_rk_definition_doc """
        What an HSGP term $(nothing_fitted ? "keeps from its settings" : "takes from its training (fit-role) axes and its settings").

        Returns `($(join(pieces, ", ")))`: per axis $(join(held[1:3], ", ", " and "))$(length(held) > 3 ? ", then " * join(held[4:end], ", ", " and ") : "").
        $(v.fixed ? "The domain is given." : "An axis's center is its mean and its half-width the largest deviation from it times the boundary factor.") The term's basis and length-scale floor read
        this value, so a prediction uses what the training data fitted."""
    name, doc
end

# The projection of `orthogonal_to=` fitted on `fit_basis`, the basis at the fit
# rows: the law of `_brm_hsgp_projection_fit`, per level for a `by=` term
# (decision 15hn91t). Pushes its statements and returns the fitted names.
function _rk_ast_hsgp_projection_fit!(body, v, fit_basis)
    _rk_ast_hsgp_projection_fit!(Val(v.orthogonal), body, v, fit_basis)
end

function _rk_ast_hsgp_projection_fit!(::Val{:groups}, body, v, fit_basis)
    if v.masked
        groups = _rk_hsgp_plate(:(1:length(projection_groups_fit)), :j,
            :(return projection_groups_fit[j][mask_fit .> 0]))
        push!(body.args, :(selected_groups = $groups),
            :(group_projection = brm_hsgp_group_projection_fit(
                $fit_basis[mask_fit .> 0, :], Tuple(selected_groups))))
    else
        push!(body.args, :(group_projection = brm_hsgp_group_projection_fit(
            $fit_basis, projection_groups_fit)))
    end
    Any[:group_projection]
end

function _rk_ast_hsgp_projection_fit!(::Val, body, v, fit_basis)
    columns = :(1:size($fit_basis, 2))
    if v.orthogonal === :intercept && !v.by_level
        count = v.masked ? :(sum(mask_fit)) : :(length(fit_phi))
        push!(body.args, :(column_means = $(_rk_hsgp_plate(columns, :b, Expr(:block,
            :(fit_phi = $fit_basis[:, b]), :(return sum(fit_phi) / $count))))))
        return Any[:column_means]
    elseif v.orthogonal === :intercept
        in_level = v.masked ? :(ifelse.(group_fit .== g, 1.0, 0.0) .* mask_fit) :
            :(ifelse.(group_fit .== g, 1.0, 0.0))
        means = _rk_hsgp_plate(columns, :b,
            :(return sum($fit_basis[:, b] .* in_level) / level_rows))
        push!(body.args, :(level_means = $(_rk_hsgp_plate(:(1:maximum(group_fit)), :g,
            Expr(:block, :(in_level = $in_level), :(level_rows = sum(in_level)),
                :(means = $means), :(return means))))),
            :(column_means = stack(level_means; dims=2)))
        return Any[:column_means]
    end
    v.masked && error(
        "BRM backend lowering: internal error — `orthogonal_to=:linear` with `rows=`")
    push!(body.args, :(x = X_fit[:, 1]))
    if !v.by_level
        fits = _rk_hsgp_plate(columns, :b, Expr(:block,
            :(fit_phi = $fit_basis[:, b]),
            :(phi_mean = sum(fit_phi) / length(fit_phi)),
            :(fit_centered = fit_phi .- phi_mean),
            :(return [phi_mean, axis_ss > 1e-12 ?
                sum(fit_axis_centered .* fit_centered) / axis_ss : 0.0])))
        push!(body.args, :(axis_mean = sum(x) / length(x)),
            :(fit_axis_centered = x .- axis_mean),
            :(axis_ss = sum(fit_axis_centered .^ 2)),
            :(column_fits = $fits),
            :(projection = stack(column_fits; dims=2)),
            :(column_means = projection[1, :]), :(slopes = projection[2, :]))
        return Any[:axis_mean, :axis_ss, :column_means, :slopes]
    end
    fits = _rk_hsgp_plate(columns, :b, Expr(:block,
        :(fit_phi = $fit_basis[:, b]),
        :(phi_mean = sum(fit_phi .* in_level) / level_rows),
        :(fit_centered = (fit_phi .- phi_mean) .* in_level),
        :(return [phi_mean, axis_ss > 1e-12 ?
            sum(fit_axis_centered .* fit_centered) / axis_ss : 0.0])))
    level = Expr(:block,
        :(in_level = ifelse.(group_fit .== g, 1.0, 0.0)),
        :(level_rows = sum(in_level)),
        :(axis_mean = sum(x .* in_level) / level_rows),
        :(fit_axis_centered = (x .- axis_mean) .* in_level),
        :(axis_ss = sum(fit_axis_centered .^ 2)),
        :(column_fits = $fits),
        :(level_projection = stack(column_fits; dims=2)),
        :(return vcat([axis_mean], level_projection[1, :], level_projection[2, :])))
    push!(body.args, :(B = size($fit_basis, 2)),
        :(level_fits = $(_rk_hsgp_plate(:(1:maximum(group_fit)), :g, level))),
        :(projection = stack(level_fits; dims=2)),
        :(axis_means = projection[1, :]),
        :(column_means = projection[2:(1 + B), :]),
        :(slopes = projection[(2 + B):(1 + 2 * B), :]))
    Any[:axis_means, :column_means, :slopes]
end

# -- The basis at the rows ----------------------------------------------------

# The squared frequency of every basis function along every axis. `empty`: the
# basis may have no function (`k = 0` on an axis), which the graph admits.
function _rk_ast_hsgp_frequencies!(definitions, taken; empty::Bool=false)
    stacked = empty ? :(isempty(frequencies) ? zeros(0, length(modes)) :
        stack(frequencies; dims=1)) : :(stack(frequencies; dims=1))
    body = Base.remove_linenums!(quote
        frequencies = ReactiveKernels.plate(1:prod(modes)) do b
            row = ReactiveKernels.plate(1:length(modes)) do j
                mode = div(b - 1, prod(modes[1:j-1])) % modes[j] + 1
                return (mode * pi / (2 * width[j]))^2
            end
            return row
        end
        omega2 = $stacked
        return omega2
    end)
    doc = @_rk_definition_doc """
        The squared frequencies of an HSGP basis: `omega2[b, j]` is basis function `b`'s
        along axis `j`, `(m * pi / (2 * width[j]))^2` for its mode `m` on that axis. Basis
        function `b` combines the axes' modes in column-major order.$(empty ?
        " `k = 0` on an axis leaves none." : "")"""
    _rk_ast_shared_definition!(definitions, taken,
        empty ? "brm_hsgp_possibly_empty_frequencies" : "brm_hsgp_frequencies",
        Any[:modes, :width], body; kernel=true, doc)
end

# The eigenfunctions every squared-exponential basis is built from. `latent`
# axes are model values: their basis is differentiated, and has at least one
# row, so it is stacked without the guard for an empty design.
function _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent::Bool, empty::Bool=false)
    stacked = latent ? :(stack(rows; dims=1)) :
        :(isempty(rows) ? zeros(0, B) : stack(rows; dims=1))
    frequencies = _rk_ast_hsgp_frequencies!(definitions, taken; empty)
    body = Base.remove_linenums!(quote
        D = length(modes)
        B = prod(modes)
        omega2 = $frequencies(modes, width)
        rows = ReactiveKernels.plate(1:size(X, 1)) do i
            values = ReactiveKernels.plate(1:B) do b
                factors = ReactiveKernels.plate(1:D) do j
                    return sin(sqrt(omega2[b, j]) * (X[i, j] - center[j] + width[j])) /
                        sqrt(width[j])
                end
                return prod(factors)
            end
            return values
        end
        PHI = $stacked
        return (PHI, omega2)
    end)
    doc = @_rk_definition_doc """
        The Laplacian eigenfunctions an HSGP basis is built from, for any number of axes.

        `X` holds one row per point and one column per axis (a vector for one axis); axis `j`
        has `modes[j]` basis functions on the interval `center[j] ± width[j]`. Returns
        `(PHI, omega2)`: `PHI[i, b]` is basis function `b` at point `i`, the product over the
        axes of `sin(sqrt(omega2[b, j]) * (X[i, j] - center[j] + width[j])) / sqrt(width[j])`,
        and `omega2[b, j]` its squared frequency along axis `j`."""
    _rk_ast_shared_definition!(definitions, taken, _rk_hsgp_name("brm_hsgp",
            empty ? "possibly_empty" : "", latent ? "latent" : "", "eigenfunctions"),
        Any[:X, :modes, :center, :width], body; kernel=true, doc)
end

# The eigenfunctions of a basis whose kernel may be periodic (`cov_by` listing
# `:periodic`; one axis): the periodic kernel's cosines and sines of the
# harmonics of `2pi / period`, as `_rk_ast_hsgp_periodic_basis_body!` writes
# them, when `spectrum[4] == 3`, and the sine basis otherwise. `omega2` is then
# each column's harmonic index, or its squared frequency, as one column. Both
# are data, so the term's code picks between two data values.
function _rk_ast_hsgp_cyclic_eigenfunctions!(definitions, taken; empty::Bool=false)
    sine = _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=false, empty)
    frequencies = _rk_ast_hsgp_cyclic_frequencies!(definitions, taken; empty)
    body = Base.remove_linenums!(quote
        (sine_basis, sine_omega2) = $sine(X, modes, center, width)
        omega2 = $frequencies(modes, width, spectrum)
        harmonics = Float64.(1:modes[1])
        angles = X[:, 1] .* transpose((2pi / period[1]) .* harmonics)
        waves = hcat(cos.(angles), sin.(angles))
        PHI = spectrum[4] == 3 ? waves : sine_basis
        return (PHI, omega2)
    end)
    doc = @_rk_definition_doc """
        The eigenfunctions of an HSGP term whose kernel may be periodic, at the points `X`
        (one axis). For the periodic kernel (`spectrum[4] == 3`) `PHI` holds the cosines,
        then the sines, of the harmonics of `2pi / period[1]` and `omega2` each column's
        harmonic index; otherwise they are the sine basis on `center ± width` and its
        squared frequencies. Returns `(PHI, omega2)`."""
    _rk_ast_shared_definition!(definitions, taken, _rk_hsgp_name("brm_hsgp",
            empty ? "possibly_empty" : "", "with_periodic_eigenfunctions"),
        Any[:X, :modes, :center, :width, :period, :spectrum], body; kernel=true, doc)
end

# The frequencies of a basis whose kernel may be periodic, one column: each
# periodic column's harmonic index (cosines, then sines) when `spectrum[4] ==
# 3`, the sine basis's squared frequencies otherwise.
function _rk_ast_hsgp_cyclic_frequencies!(definitions, taken; empty::Bool=false)
    sine = _rk_ast_hsgp_frequencies!(definitions, taken; empty)
    body = Base.remove_linenums!(quote
        sine_omega2 = $sine(modes, width)
        harmonics = Float64.(1:modes[1])
        orders = ReactiveKernels.plate(1:1) do j
            return vcat(harmonics, harmonics)
        end
        harmonic_omega2 = stack(orders; dims=2)
        omega2 = spectrum[4] == 3 ? harmonic_omega2 : sine_omega2
        return omega2
    end)
    doc = @_rk_definition_doc """
        The frequencies of an HSGP basis whose kernel may be periodic, as one column: the
        harmonic index of each cosine and sine column for the periodic kernel
        (`spectrum[4] == 3`), each sine function's squared frequency otherwise."""
    _rk_ast_shared_definition!(definitions, taken, _rk_hsgp_name("brm_hsgp",
            empty ? "possibly_empty" : "", "with_periodic_frequencies"),
        Any[:modes, :width, :spectrum], body; kernel=true, doc)
end

# `<basis matrix>(X, [mask,] basis[, group_index])`, which returns
# `(PHI, omega2)`: the term's basis at the rows, from its fitted basis. Returns
# the graph, its arguments and the term's own values for them.
function _rk_ast_hsgp_basis_matrix!(definitions, term, taken, v, basis)
    options = term.options
    formals, actuals = Any[], Any[]
    argument!(formal, actual) = (push!(formals, formal); push!(actuals, actual))
    body = Expr(:block)
    if v.periodic
        argument!(:axis, only(term.columns))
        v.masked && argument!(:mask, _rk_hsgp_mask(term))
        argument!(:basis, basis)
        name, doc = _rk_ast_hsgp_periodic_basis_body!(body, v)
    else
        argument!(:X, _rk_hsgp_axes_value(term.columns))
        v.masked && argument!(:mask, _rk_hsgp_mask(term))
        argument!(:basis, basis)
        v.cyclic && argument!(:spectrum, :spectrum)
        v.by_level && argument!(:group_index, options.group_index)
        v.orthogonal === :groups && argument!(:projection_groups,
            Expr(:tuple, options.projection_sources...))
        name, doc = _rk_ast_hsgp_row_basis_body!(definitions, taken, body, v)
    end
    entry = _rk_ast_shared_definition!(definitions, taken, name, formals, body; kernel=true, doc)
    entry, formals, actuals
end

function _rk_ast_hsgp_row_basis_body!(definitions, taken, body, v)
    pieces = Any[:modes, :center, :width]
    v.cyclic && push!(pieces, :period)
    v.clamped && push!(pieces, :lower, :upper)
    v.anchored && push!(pieces, :anchor)
    fitted_projection = v.orthogonal !== nothing && v.fitted
    fitted_projection && append!(pieces,
        v.orthogonal === :groups ? (:group_projection,) :
        v.orthogonal === :intercept ? (:column_means,) :
        v.by_level ? (:axis_means, :column_means, :slopes) :
        (:axis_mean, :axis_ss, :column_means, :slopes))
    push!(body.args, Expr(:(=), Expr(:tuple, pieces...), :basis))
    raw = v.cyclic ? _rk_ast_hsgp_cyclic_eigenfunctions!(definitions, taken; v.empty) :
        _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=v.latent, v.empty)
    # A basis that may be periodic also reads the period and the kernel.
    settings = v.cyclic ? (:modes, :center, :width, :period, :spectrum) :
        (:modes, :center, :width)
    at = v.clamped ? :(clamp.(X, transpose(lower), transpose(upper))) : :X
    # The steps between the eigenfunctions and the term's basis, in order: an
    # anchored term subtracts the basis at its anchor, a masked one zeroes the
    # rows outside its mask (decision 1fk9b29), `orthogonal_to=` projects.
    steps = Pair{Symbol,Any}[]
    value = :eigenfunctions
    if v.anchored
        anchor = v.clamped ? :(clamp.(transpose(anchor), transpose(lower), transpose(upper))) :
            :(transpose(anchor))
        push!(body.args, :((at_anchor, anchor_omega2) = $raw($anchor, $(settings...))))
        push!(steps, :shifted => :($value .- at_anchor))
        value = :shifted
    end
    if v.masked
        push!(steps, :kept => :(mask .* $value))
        value = :kept
    end
    if v.orthogonal === :groups && fitted_projection
        labels = v.masked ? :(ifelse.(mask .> 0, projection_groups[j],
            first(group_projection.levels[j]))) : :(projection_groups[j])
        indices = _rk_hsgp_plate(:(1:length(projection_groups)), :j,
            :(return brm_level_indices($labels, group_projection.levels[j])))
        offsets = _rk_hsgp_plate(:(1:length(projection_groups)), :j,
            :(return group_projection.coefficients[j][group_indices[j], b]))
        columns = _rk_hsgp_plate(:(1:size($value, 2)), :b,
            Expr(:block, :(offsets = $offsets), :(return $value[:, b] - sum(offsets))))
        push!(steps, :group_indices => indices, :projected_columns => columns,
            :projected => :(stack(projected_columns; dims=2)),
            :PHI => (v.masked ? :(mask .* projected) : :projected))
    elseif v.orthogonal === :intercept && fitted_projection
        means = v.by_level ? :(transpose(column_means[:, group_index])) :
            :(transpose(column_means))
        centered = :($value .- $means)
        push!(steps, :PHI => (v.masked ? :(mask .* ($centered)) : centered))
    elseif v.orthogonal === :linear && fitted_projection && v.by_level
        push!(steps, :axis_centered => :(X[:, 1] .- axis_means[group_index]),
            :PHI => :(($value .- transpose(column_means[:, group_index])) .-
                axis_centered .* transpose(slopes[:, group_index])))
    elseif v.orthogonal === :linear && fitted_projection
        push!(steps, :axis_centered => :(X[:, 1] .- axis_mean),
            :centered => :($value .- transpose(column_means)),
            :PHI => :(axis_ss > 1e-12 ? centered .- axis_centered .* transpose(slopes) :
                centered))
    elseif v.orthogonal === :intercept
        # No fit-role rows (a model-derived axis): the current rows' own
        # column means at every draw, as SB's `brm_hsgp_center_columns`.
        centered = :(phi .- sum(phi) / $(v.masked ? :(sum(mask)) : :(length(phi))))
        push!(steps, :columns => _rk_hsgp_plate(:(1:size($value, 2)), :b, Expr(:block,
                :(phi = $value[:, b]),
                Expr(:return, v.masked ? :(mask .* ($centered)) : centered))),
            :PHI => :(stack(columns; dims=2)))
    elseif v.orthogonal === :linear
        # The law of SB's in-graph `brm_hsgp_orthogonalize_linear`, including
        # its degenerate-axis guard.
        push!(steps, :x => :(X[:, 1]), :axis_centered => :(x .- sum(x) / length(x)),
            :axis_ss => :(sum(axis_centered .^ 2)),
            :columns => _rk_hsgp_plate(:(1:size($value, 2)), :b, Expr(:block,
                :(phi = $value[:, b]), :(centered = phi .- sum(phi) / length(phi)),
                :(return axis_ss > 1e-12 ? centered .- axis_centered .*
                    (sum(axis_centered .* centered) / axis_ss) : centered))),
            :PHI => :(stack(columns; dims=2)))
    end
    # The last step is the basis itself.
    if isempty(steps)
        push!(body.args, :((PHI, omega2) = $raw($at, $(settings...))))
    else
        push!(body.args, :((eigenfunctions, omega2) = $raw($at, $(settings...))))
        steps[end] = :PHI => last(last(steps))
        append!(body.args, (Expr(:(=), name, step) for (name, step) in steps))
    end
    push!(body.args, :(return (PHI, omega2)))
    words = _rk_hsgp_basis_words(v)
    how = String[]
    v.clamped && push!(how, "evaluated at each value clamped into its training range")
    v.anchored && push!(how, "shifted to vanish at the anchor")
    v.masked && push!(how, "zero on the rows outside the term's mask")
    v.cyclic && pushfirst!(how, "the periodic kernel's cosines and sines when `spectrum` selects it")
    v.orthogonal === :intercept && push!(how, "with each column's mean$(v.by_level ? " over the row's level" : "") removed")
    v.orthogonal === :linear && push!(how, "with each column's mean and its slope on the axis$(v.by_level ? ", fitted on the row's level," : "") removed")
    v.orthogonal === :groups && push!(how, "with the fitted joint projection onto its grouping factors removed")
    doc = @_rk_definition_doc """
        The basis of an HSGP term at the rows of `X`, from its fitted basis.

        Returns `(PHI, omega2)`: one column of `PHI` per basis function$(isempty(how) ? "" : ", " * join(how, ", ")),
        and `omega2`, the squared frequencies the spectral density reads."""
    _rk_hsgp_name("brm_hsgp", words..., "basis_matrix"), doc
end

# Periodic bases have no fitted interval. The Fourier columns keep the order of
# `_brm_apply_hsgp_periodic`: cosines, then sines, without the constant
# harmonic.
function _rk_ast_hsgp_periodic_basis_body!(body, v)
    push!(body.args, Expr(:(=),
        Expr(:tuple, :modes, :period, (v.anchored ? (:anchor,) : ())...), :basis),
        :(harmonics = Float64.(1:modes[1])),
        :(omega2 = vcat(harmonics, harmonics)),
        :(w0 = 2pi / period[1]),
        :(frequencies = w0 .* harmonics),
        :(angles = Float64.(axis) .* transpose(frequencies)),
        :(waves = hcat(cos.(angles), sin.(angles))))
    value = :waves
    if v.anchored
        push!(body.args, :(anchor_angles = frequencies .* anchor[1]),
            :(anchor_waves = vcat(cos.(anchor_angles), sin.(anchor_angles))),
            :(anchored = waves .- transpose(anchor_waves)))
        value = :anchored
    end
    push!(body.args, v.masked ? :(PHI = ifelse.(mask .!= 0, $value, 0.0)) : :(PHI = $value),
        :(return (PHI, omega2)))
    doc = @_rk_definition_doc """
        The periodic HSGP Fourier basis at the rows: cosine columns followed by sine columns,
        with no constant harmonic$(v.anchored ? ", shifted to vanish at the anchor" : "")$(v.masked ? ", zero on the rows outside the term's mask" : "").

        Returns `(PHI, omega2)`: the basis and each column's harmonic index."""
    _rk_hsgp_name("brm_hsgp_periodic", v.masked ? "masked" : "", v.anchored ? "anchored" : "",
        "basis_matrix"), doc
end

# -- One-axis uniform-grid CZT preparation and adjoint projection -------------

# The harmonic-index vector of a periodic HSGP term, without materializing the
# n × 2K basis matrix.
function _rk_ast_hsgp_periodic_frequencies!(definitions, taken)
    body = Base.remove_linenums!(quote
        modes = basis[1]
        harmonics = Float64.(1:modes[1])
        omega2 = vcat(harmonics, harmonics)
        return omega2
    end)
    doc = @_rk_definition_doc """
        The harmonic-index vector of a periodic HSGP basis: `1:K` for the cosine columns
        followed by `1:K` for the sine columns."""
    _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_periodic_frequencies",
        Any[:basis], body; kernel=true, doc)
end

# When a prepare kernel below uses the transform: on a uniform grid, where
# `brm_hsgp_transform_pays` expects it to cost less than the stored matrix.
# `_rk_with_hsgp_transform` leaves out the size rule, for tests on small grids.
_rk_hsgp_transform_condition(entries, points, transforms) = _rk_hsgp_transform() ?
    :(is_uni_grid && M > 0) :
    :(is_uni_grid && M > 0 &&
        brm_hsgp_transform_pays($entries, $points, M, $transforms))

# Prepare one-axis sine-basis evaluation: detect a strict finite uniform grid,
# plan `FourierTools.plan_czt` with zero dense matrix materialization on uniform
# grids, and fall back to exact dense eigenfunctions on irregular, empty,
# singleton, or `k = 0` grids. Keeps the literal `(PHI, omega2) = brm_hsgp_...`
# call so downstream graph-structure checks still see the eigenfunction kernel.
function _rk_ast_hsgp_sine_prepare!(definitions, taken; empty::Bool=false)
    raw = _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=false, empty)
    body = Base.remove_linenums!(quote
        axis_f = Float64.(axis)
        (is_uni_grid, x0, dx) = brm_hsgp_uniform_grid(axis_f)
        M = Int(modes[1])
        use_czt = $(_rk_hsgp_transform_condition(:(length(axis_f) * M), :(length(axis_f)), 1))
        X = use_czt ? zeros(Float64, 0) : axis_f
        (PHI, omega2) = $raw(X, modes, center, width)
        L = Float64(width[1])
        n_out = use_czt ? length(axis_f) : 0
        n_in = use_czt ? M : 0
        w0 = use_czt ? (pi / (2.0 * L)) : 0.0
        phase0 = use_czt ? (w0 * (x0 - Float64(center[1]) + L)) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        inv_sqrt_L = use_czt ? (1.0 / sqrt(L)) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-phase0), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? (inv_sqrt_L .* cis.(phase0 .+ step .* Float64.(0:(n_out - 1)))) :
            zeros(ComplexF64, 0)
        return (use_czt, plan, shift, PHI, omega2)
    end)
    doc = @_rk_definition_doc """
        Prepare a one-axis HSGP sine basis at `axis`: plans a `FourierTools.plan_czt`
        transform on strict finite uniform grids without materializing an n × M matrix,
        and falls back to exact dense eigenfunctions otherwise."""
    _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", empty ? "possibly_empty" : "", "sine_prepare"),
        Any[:axis, :modes, :center, :width], body; kernel=true, doc)
end

# Prepare grouped (`by=`) one-axis sine-basis evaluation on a shared uniform
# grid of length `T` (`n_groups * T <= 4 * n`), falling back to exact dense
# eigenfunctions when no bounded shared grid covers every row.
function _rk_ast_hsgp_grouped_sine_prepare!(definitions, taken; empty::Bool=false)
    raw = _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=false, empty)
    body = Base.remove_linenums!(quote
        axis_f = Float64.(axis)
        (is_uni_grid, x0, dx, grid_T, grid_pos) = brm_hsgp_shared_uniform_grid(axis_f, n_groups)
        M = Int(modes[1])
        use_czt = $(_rk_hsgp_transform_condition(:(length(axis_f) * M), :grid_T, :n_groups))
        X = use_czt ? zeros(Float64, 0) : axis_f
        (PHI, omega2) = $raw(X, modes, center, width)
        L = Float64(width[1])
        n_out = use_czt ? grid_T : 0
        n_in = use_czt ? M : 0
        w0 = use_czt ? (pi / (2.0 * L)) : 0.0
        phase0 = use_czt ? (w0 * (x0 - Float64(center[1]) + L)) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        inv_sqrt_L = use_czt ? (1.0 / sqrt(L)) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-phase0), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? (inv_sqrt_L .* cis.(phase0 .+ step .* Float64.(0:(n_out - 1)))) :
            zeros(ComplexF64, 0)
        return (use_czt, grid_pos, plan, shift, PHI, omega2)
    end)
    doc = @_rk_definition_doc """
        Prepare a grouped (`by=`) one-axis HSGP sine basis at `axis`: plans one shared
        `FourierTools.plan_czt` transform when every row lies on a bounded shared uniform
        grid, and falls back to exact dense eigenfunctions otherwise."""
    _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", empty ? "possibly_empty" : "", "grouped_sine_prepare"),
        Any[:axis, :modes, :center, :width, :n_groups], body; kernel=true, doc)
end

# Prepare one-axis periodic-basis evaluation without materializing n × 2K on
# strict uniform grids.
function _rk_ast_hsgp_periodic_prepare!(definitions, taken)
    body = Base.remove_linenums!(quote
        modes = basis[1]
        period = basis[2]
        axis_f = Float64.(axis)
        (is_uni_grid, x0, dx) = brm_hsgp_uniform_grid(axis_f)
        M = Int(modes[1])
        use_czt = $(_rk_hsgp_transform_condition(:(2 * length(axis_f) * M), :(length(axis_f)), 1))
        n_out = use_czt ? length(axis_f) : 0
        n_in = use_czt ? M : 0
        w0 = 2pi / Float64(period[1])
        phase0 = use_czt ? (w0 * x0) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-phase0), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? cis.(phase0 .+ step .* Float64.(0:(n_out - 1))) :
            zeros(ComplexF64, 0)
        harmonics = Float64.(1:M)
        frequencies = w0 .* harmonics
        x_dense = use_czt ? zeros(Float64, 0) : axis_f
        angles = x_dense .* transpose(frequencies)
        PHI = hcat(cos.(angles), sin.(angles))
        return (use_czt, M, plan, shift, PHI, frequencies)
    end)
    doc = @_rk_definition_doc """
        Prepare a one-axis periodic HSGP Fourier basis at `axis`: plans a
        `FourierTools.plan_czt` transform on strict finite uniform grids without
        materializing an n × 2K matrix, and falls back to exact cosines and sines otherwise."""
    _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_periodic_prepare",
        Any[:axis, :basis], body; kernel=true, doc)
end

# Prepare grouped (`by=`) one-axis periodic-basis evaluation on a shared
# uniform grid.
function _rk_ast_hsgp_grouped_periodic_prepare!(definitions, taken)
    body = Base.remove_linenums!(quote
        modes = basis[1]
        period = basis[2]
        axis_f = Float64.(axis)
        (is_uni_grid, x0, dx, grid_T, grid_pos) = brm_hsgp_shared_uniform_grid(axis_f, n_groups)
        M = Int(modes[1])
        use_czt = $(_rk_hsgp_transform_condition(:(2 * length(axis_f) * M), :grid_T, :n_groups))
        n_out = use_czt ? grid_T : 0
        n_in = use_czt ? M : 0
        w0 = 2pi / Float64(period[1])
        phase0 = use_czt ? (w0 * x0) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-phase0), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? cis.(phase0 .+ step .* Float64.(0:(n_out - 1))) :
            zeros(ComplexF64, 0)
        harmonics = Float64.(1:M)
        frequencies = w0 .* harmonics
        x_dense = use_czt ? zeros(Float64, 0) : axis_f
        angles = x_dense .* transpose(frequencies)
        PHI = hcat(cos.(angles), sin.(angles))
        return (use_czt, M, grid_pos, plan, shift, PHI, frequencies)
    end)
    doc = @_rk_definition_doc """
        Prepare a grouped (`by=`) one-axis periodic HSGP Fourier basis at `axis`: plans
        one shared `FourierTools.plan_czt` transform on a bounded shared uniform grid and
        falls back to exact cosines and sines otherwise."""
    _rk_ast_shared_definition!(definitions, taken, "brm_hsgp_grouped_periodic_prepare",
        Any[:axis, :basis, :n_groups], body; kernel=true, doc)
end

# Prepare a one-axis `cov_by` basis that may select `:periodic` (`spectrum[4] == 3`)
# or a sine kernel.
function _rk_ast_hsgp_cyclic_prepare!(definitions, taken; empty::Bool=false)
    raw = _rk_ast_hsgp_cyclic_eigenfunctions!(definitions, taken; empty)
    body = Base.remove_linenums!(quote
        axis_f = Float64.(axis)
        (is_uni_grid, x0, dx) = brm_hsgp_uniform_grid(axis_f)
        M = Int(modes[1])
        is_periodic = spectrum[4] == 3
        use_czt = $(_rk_hsgp_transform_condition(:(length(axis_f) * M), :(length(axis_f)), 1))
        X = use_czt ? zeros(Float64, 0) : axis_f
        (PHI, omega2) = $raw(X, modes, center, width, period, spectrum)
        L = Float64(width[1])
        n_out = use_czt ? length(axis_f) : 0
        n_in = use_czt ? M : 0
        w0 = use_czt ? (is_periodic ? (2pi / Float64(period[1])) : (pi / (2.0 * L))) : 0.0
        phase0 = use_czt ? (is_periodic ? (w0 * x0) : (w0 * (x0 - Float64(center[1]) + L))) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        scale = use_czt ? (is_periodic ? 1.0 : (1.0 / sqrt(L))) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-phase0), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? (scale .* cis.(phase0 .+ step .* Float64.(0:(n_out - 1)))) :
            zeros(ComplexF64, 0)
        return (use_czt, is_periodic, M, plan, shift, PHI, omega2)
    end)
    doc = @_rk_definition_doc """
        Prepare a one-axis HSGP basis whose runtime kernel may be periodic or sine:
        plans a `FourierTools.plan_czt` transform on strict uniform grids and falls back
        to exact dense eigenfunctions otherwise."""
    _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", empty ? "possibly_empty" : "", "with_periodic_prepare"),
        Any[:axis, :modes, :center, :width, :period, :spectrum], body; kernel=true, doc)
end

function _rk_ast_hsgp_grouped_cyclic_prepare!(definitions, taken; empty::Bool=false)
    raw = _rk_ast_hsgp_cyclic_eigenfunctions!(definitions, taken; empty)
    body = Base.remove_linenums!(quote
        axis_f = Float64.(axis)
        (is_uni_grid, x0, dx, grid_T, grid_pos) = brm_hsgp_shared_uniform_grid(axis_f, n_groups)
        M = Int(modes[1])
        is_periodic = spectrum[4] == 3
        use_czt = $(_rk_hsgp_transform_condition(:(length(axis_f) * M), :grid_T, :n_groups))
        X = use_czt ? zeros(Float64, 0) : axis_f
        (PHI, omega2) = $raw(X, modes, center, width, period, spectrum)
        L = Float64(width[1])
        n_out = use_czt ? grid_T : 0
        n_in = use_czt ? M : 0
        w0 = use_czt ? (is_periodic ? (2pi / Float64(period[1])) : (pi / (2.0 * L))) : 0.0
        phase0 = use_czt ? (is_periodic ? (w0 * x0) : (w0 * (x0 - Float64(center[1]) + L))) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        scale = use_czt ? (is_periodic ? 1.0 : (1.0 / sqrt(L))) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-phase0), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? (scale .* cis.(phase0 .+ step .* Float64.(0:(n_out - 1)))) :
            zeros(ComplexF64, 0)
        return (use_czt, is_periodic, M, grid_pos, plan, shift, PHI, omega2)
    end)
    doc = @_rk_definition_doc """
        Prepare a grouped (`by=`) one-axis HSGP basis whose runtime kernel may be periodic
        or sine: plans a shared `FourierTools.plan_czt` transform on a bounded shared
        uniform grid and falls back to exact dense eigenfunctions otherwise."""
    _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", empty ? "possibly_empty" : "", "grouped_with_periodic_prepare"),
        Any[:axis, :modes, :center, :width, :period, :spectrum, :n_groups], body;
        kernel=true, doc)
end

# Adjoint one-axis sine-basis action `PHI' * weights`, used during `basis_fit`
# for `orthogonal_to=:intercept` and `:linear` so projection fitting stays
# O((n + M) log(n + M)) time and O(n + M) memory on uniform grids.
function _rk_ast_hsgp_sine_adjoint!(definitions, taken; empty::Bool=false)
    raw = _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=false, empty)
    body = Base.remove_linenums!(quote
        axis_f = Float64.(axis)
        w_f = Float64.(weights)
        (is_uni_grid, x0, dx) = brm_hsgp_uniform_grid(axis_f)
        M = Int(modes[1])
        use_czt = $(_rk_hsgp_transform_condition(:(length(axis_f) * M), :(length(axis_f)), 1))
        X = use_czt ? zeros(Float64, 0) : axis_f
        (PHI, omega2) = $raw(X, modes, center, width)
        L = Float64(width[1])
        n_in = use_czt ? length(axis_f) : 0
        n_out = use_czt ? M : 0
        w0 = use_czt ? (pi / (2.0 * L)) : 0.0
        phase0 = use_czt ? (w0 * (x0 - Float64(center[1]) + L)) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        inv_sqrt_L = use_czt ? (1.0 / sqrt(L)) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-step), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? (inv_sqrt_L .* cis.(phase0 .* Float64.(1:n_out))) :
            zeros(ComplexF64, 0)
        result = use_czt ? imag.(shift .* (plan * complex.(w_f, 0.0))) :
            transpose(PHI) * w_f
        return result
    end)
    doc = @_rk_definition_doc """
        Adjoint one-axis HSGP sine-basis product `transpose(PHI) * weights`, evaluated via
        `FourierTools.plan_czt` on strict finite uniform grids without materializing an
        n × M matrix, and via dense eigenfunctions otherwise."""
    _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", empty ? "possibly_empty" : "", "sine_adjoint"),
        Any[:axis, :modes, :center, :width, :weights], body; kernel=true, doc)
end

function _rk_ast_hsgp_grouped_sine_adjoint_prepare!(definitions, taken; empty::Bool=false)
    raw = _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=false, empty)
    body = Base.remove_linenums!(quote
        axis_f = Float64.(axis)
        (is_uni_grid, x0, dx, grid_T, grid_pos) = brm_hsgp_shared_uniform_grid(axis_f, n_groups)
        M = Int(modes[1])
        use_czt = $(_rk_hsgp_transform_condition(:(length(axis_f) * M), :grid_T, :n_groups))
        X = use_czt ? zeros(Float64, 0) : axis_f
        (PHI, omega2) = $raw(X, modes, center, width)
        L = Float64(width[1])
        n_in = use_czt ? grid_T : 0
        n_out = use_czt ? M : 0
        w0 = use_czt ? (pi / (2.0 * L)) : 0.0
        phase0 = use_czt ? (w0 * (x0 - Float64(center[1]) + L)) : 0.0
        step = use_czt ? (w0 * dx) : 0.0
        inv_sqrt_L = use_czt ? (1.0 / sqrt(L)) : 0.0
        plan = plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
            a=cis(-step), w=cis(step), src_center=(1,), dst_center=(1,))
        shift = use_czt ? (inv_sqrt_L .* cis.(phase0 .* Float64.(1:n_out))) :
            zeros(ComplexF64, 0)
        return (use_czt, grid_T, grid_pos, plan, shift, PHI)
    end)
    doc = @_rk_definition_doc """
        Prepare adjoint one-axis HSGP sine-basis projections over a bounded shared uniform
        grid for grouped (`by=`) `orthogonal_to=` fitting, falling back to dense
        eigenfunctions otherwise."""
    _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", empty ? "possibly_empty" : "", "grouped_sine_adjoint_prepare"),
        Any[:axis, :modes, :center, :width, :n_groups], body; kernel=true, doc)
end

function _rk_ast_hsgp_uniform_projection_fit!(definitions, taken, body, v, at)
    if !v.by_level
        adjoint = _rk_ast_hsgp_sine_adjoint!(definitions, taken; v.empty)
        if v.orthogonal === :intercept
            mean_weights = v.masked ? :(Float64.(mask_fit) ./ sum(mask_fit)) :
                :(fill(1.0 / length(X_fit), length(X_fit)))
            push!(body.args, :(mean_weights = $mean_weights),
                :(column_means = $adjoint($at, modes, center, width, mean_weights)))
            return Any[:column_means]
        end
        v.masked && error(
            "BRM backend lowering: internal error — `orthogonal_to=:linear` with `rows=`")
        push!(body.args, :(x = Float64.(X_fit)),
            :(axis_mean = sum(x) / length(x)),
            :(fit_axis_centered = x .- axis_mean),
            :(axis_ss = sum(fit_axis_centered .^ 2)),
            :(mean_weights = fill(1.0 / length(x), length(x))),
            :(column_means = $adjoint($at, modes, center, width, mean_weights)),
            :(raw_dots = $adjoint($at, modes, center, width, fit_axis_centered)),
            :(slopes = axis_ss > 1e-12 ?
                (raw_dots .- sum(fit_axis_centered) .* column_means) ./ axis_ss :
                zeros(Float64, prod(modes))))
        return Any[:axis_mean, :axis_ss, :column_means, :slopes]
    end
    prep_adj = _rk_ast_hsgp_grouped_sine_adjoint_prepare!(definitions, taken; v.empty)
    push!(body.args, :(n_fit_groups = maximum(group_fit)),
        :((use_czt, grid_T, grid_pos, plan_adj, shift_adj, fit_raw) =
            $prep_adj($at, modes, center, width, n_fit_groups)))
    if v.orthogonal === :intercept
        in_level = v.masked ? :(ifelse.(group_fit .== g, 1.0, 0.0) .* mask_fit) :
            :(ifelse.(group_fit .== g, 1.0, 0.0))
        w_expr = v.masked ? :((mask_fit .* in_level) ./ level_rows) : :(in_level ./ level_rows)
        level = Expr(:block,
            :(in_level = $in_level),
            :(level_rows = sum(in_level)),
            :(w_mean = $w_expr),
            :(return use_czt ?
                imag.(shift_adj .* (plan_adj * complex.(brm_hsgp_scatter_sum(w_mean, grid_pos, grid_T), 0.0))) :
                transpose(fit_raw) * w_mean))
        push!(body.args,
            :(level_means = $(_rk_hsgp_plate(:(1:n_fit_groups), :g, level))),
            :(column_means = stack(level_means; dims=2)))
        return Any[:column_means]
    end
    v.masked && error(
        "BRM backend lowering: internal error — `orthogonal_to=:linear` with `rows=`")
    level = Expr(:block,
        :(in_level = ifelse.(group_fit .== g, 1.0, 0.0)),
        :(level_rows = sum(in_level)),
        :(axis_mean = sum(x .* in_level) / level_rows),
        :(fit_axis_centered = (x .- axis_mean) .* in_level),
        :(axis_ss = sum(fit_axis_centered .^ 2)),
        :(w_mean = in_level ./ level_rows),
        :(phi_mean = use_czt ?
            imag.(shift_adj .* (plan_adj * complex.(brm_hsgp_scatter_sum(w_mean, grid_pos, grid_T), 0.0))) :
            transpose(fit_raw) * w_mean),
        :(raw_dots = use_czt ?
            imag.(shift_adj .* (plan_adj * complex.(brm_hsgp_scatter_sum(fit_axis_centered, grid_pos, grid_T), 0.0))) :
            transpose(fit_raw) * fit_axis_centered),
        :(phi_slope = axis_ss > 1e-12 ?
            (raw_dots .- sum(fit_axis_centered) .* phi_mean) ./ axis_ss :
            zeros(Float64, B)),
        :(return vcat([axis_mean], phi_mean, phi_slope)))
    push!(body.args, :(x = Float64.(X_fit)), :(B = prod(modes)),
        :(level_fits = $(_rk_hsgp_plate(:(1:n_fit_groups), :g, level))),
        :(projection = stack(level_fits; dims=2)),
        :(axis_means = projection[1, :]),
        :(column_means = projection[2:(1 + B), :]),
        :(slopes = projection[(2 + B):(1 + 2 * B), :]))
    Any[:axis_means, :column_means, :slopes]
end

# -- The length-scale floor ---------------------------------------------------

# `<id>_rho_floor = <floor>(basis)`: the validity floor
# `(4L/pi) * sqrt(log(100) / (m^2 - 1))` per axis (`0.0` for a single mode); a
# term with one length scale takes the largest. Returns the name.
function _rk_ast_hsgp_rho_floor!(definitions, statements, term, taken, v, basis, bindings;
        spectrum=get(term.options, :spectrum_input, nothing))
    if v.periodic || v.cyclic
        # The periodic validity-floor bisection as a data-only scan, with the
        # arithmetic and iteration count of `_brm_hsgp_periodic_rho_lower`.
        bessel = _rk_value_callee!(bindings, SpecialFunctions.besselix, taken)
        body = Base.remove_linenums!(quote
            modes = basis[1]
            K = modes[1]
            target = $(_BRM_HSGP_WEIGHT_THRESHOLD^-2)
            low_ratio = $bessel(K, 1e-12) / $bessel(1, 1e-12) - target
            high_ratio = $bessel(K, 1e7) / $bessel(1, 1e7) - target
            valid = K <= 1 || (low_ratio < 0 && high_ratio > 0)
            checked_K = valid ? K : error("hsgp: internal periodic validity-floor bracket failed")
            bounds = ReactiveKernels.scan(1:200; init=(log(1e-12), log(1e7))) do bracket, step
                lo = bracket[1]
                hi = bracket[2]
                mid = (lo + hi) / 2
                a = exp(mid)
                below = $bessel(checked_K, a) / $bessel(1, a) - target < 0
                next_lo = below ? mid : lo
                next_hi = below ? hi : mid
                ((next_lo, next_hi), (next_lo + next_hi) / 2)
            end
            rho_floor = checked_K > 1 ? 1 / sqrt(exp(bounds[end])) : 0.0
            return rho_floor
        end)
        doc = @_rk_definition_doc """
            The periodic length-scale floor: the scale where the last harmonic's
            spectral amplitude is 1/100 of the first. A single harmonic has floor zero."""
        name = "brm_hsgp_periodic_rho_floor"
        if v.cyclic
            # The floor of the selected kernel: the periodic one above, or the
            # sine basis's below (one axis).
            periodic_floor = _rk_ast_shared_definition!(definitions, taken, name,
                Any[:basis], body; kernel=true, doc)
            body = Base.remove_linenums!(quote
                modes = basis[$(_RK_HSGP_BASIS_SLOTS.modes)]
                width = basis[$(_RK_HSGP_BASIS_SLOTS.width)]
                sine_floor = modes[1] <= 1 ? 0.0 : spectrum[3] * (4 * width[1] / pi) *
                    sqrt(log($(_BRM_HSGP_WEIGHT_THRESHOLD)) / (modes[1]^2 - 1))
                periodic_floor = $periodic_floor(basis)
                rho_floor = spectrum[4] == 3 ? periodic_floor : sine_floor
                return rho_floor
            end)
            doc = @_rk_definition_doc """
                The length-scale floor of an HSGP term whose kernel may be periodic: the
                periodic floor when `spectrum[4] == 3`, otherwise `spectrum[3]` (the
                kernel's factor) times `(4L / pi) * sqrt(log(threshold) / (m^2 - 1))` for `m`
                basis functions on half-width `L` (`0.0` for at most one function)."""
            name = "brm_hsgp_with_periodic_rho_floor"
        end
    else
        # A Matérn kernel's floor is the squared-exponential one times its
        # kernel's factor, the third entry of `spectrum` (`_brm_hsgp_floor_factor`).
        scaled = v.matern ? :(spectrum[3] * (4 * width[j] / pi)) : :((4 * width[j] / pi))
        # A basis that may be empty (`k = 0`) has no floor.
        floors = _rk_hsgp_plate(:(1:length(modes)), :j,
            :(return $(v.empty ? :(modes[j] <= 1) : :(modes[j] == 1)) ? 0.0 : $scaled *
                sqrt(log($(_BRM_HSGP_WEIGHT_THRESHOLD)) / (modes[j]^2 - 1))))
        body = Expr(:block,
            :(modes = basis[$(_RK_HSGP_BASIS_SLOTS.modes)]),
            :(width = basis[$(_RK_HSGP_BASIS_SLOTS.width)]),
            :(floors = $floors),
            (v.scalar ? (:(rho_floor = maximum(floors)), :(return rho_floor)) :
                (:(return floors),))...)
        doc = @_rk_definition_doc """
            The smallest length scale $(v.matern && !v.selected ? "a Matérn" : "an") HSGP term's basis resolves$(v.scalar ? "" : ", per axis").

            For `m` basis functions on an axis of half-width `L` the floor is
            $(v.matern ? "`spectrum[3]` (the kernel's factor) times " : "")`(4L / pi) * sqrt(log(threshold) / (m^2 - 1))` (`0.0` for $(v.empty ? "at most one function" : "one function")), below
            which the omitted frequencies would carry too much weight.$(v.scalar ? " A term with one length scale takes the largest over its axes." : "")"""
        name = _rk_hsgp_name("brm_hsgp", v.empty ? "possibly_empty" : "",
            _rk_hsgp_kernel_word(v), v.scalar ? "rho_floor" : "axis_rho_floors")
    end
    formals = v.matern ? Any[:basis, :spectrum] : Any[:basis]
    entry = _rk_ast_shared_definition!(definitions, taken, name, formals, body;
        kernel=true, doc)
    floor = _rk_ast_fresh_name(string(term.options.id, "_rho_floor"), taken)
    push!(statements, Expr(:(=), floor, v.matern ?
        Expr(:call, entry, basis, spectrum) : Expr(:call, entry, basis)))
    floor
end

# -- The spectral weights and the term's value --------------------------------

# The spectral-weighted basis product, in two graphs: the weights' spectral
# scales, which the caller binds to the local `scales` names so that they are a
# value of the program (learned SVI centering reads an HSGP weight's scale
# there, src/nlme_svi_centering.jl), and the product of the basis, those scales
# and the standardized weights `z`. Returns both calls. `inputs` pairs each
# graph argument with the caller's value: a squared-exponential term passes its
# axes (`X`, a `mask`) and its fitted `basis`, from which the graphs compose the
# frequencies and the basis at the rows; a periodic term passes its prepared
# `PHI` and `omega2`. The scales are a vector over the modes, or levels × modes
# when a hyper-predictor scales `sd` or `length_scale` by level. `prescaled=true`
# is the value graph of a term stated as its law (law era 3): `z` is then the
# weights themselves, `beta ~ Normal(0, scales)`, and the graph reads no scales.
function _rk_ast_hsgp_spectral!(definitions, term, taken, inputs, sigma, rho, z, scales,
        bindings; group_index=nothing, group_rows=nothing, multigroup=nothing, at=nothing,
        multiply=nothing, prescaled::Bool=false)
    prescaled && multigroup !== nothing && error("RK backend: internal: a multigroup " *
        "HSGP term's weights are not independent, so it has no pre-scaled value graph")
    options = term.options
    held = Dict{Symbol,Any}(inputs)
    periodic = get(options, :cov, :exp_quad) === :periodic
    v = _rk_hsgp_variant(term)
    # One length scale, or one per axis as a vector. An ungrouped term with a
    # single axis draws the scalar `rho_iso` whatever `iso=` says; a grouped
    # block assembles a vector whenever `iso=false`.
    scalar = periodic || options.iso || rho === :rho_iso
    rho_by_group = any(p -> p.hyper === :length_scale, options.hyper_plans)
    sigma_by_group = any(p -> p.hyper === :sd, options.hyper_plans)
    by_group = group_index !== nothing && (sigma_by_group || rho_by_group)
    predicted = group_index === nothing && (sigma_by_group || rho_by_group)
    # The square root of the covariance's spectral density at every basis
    # function: for the squared-exponential kernel
    # `sigma * prod_j sqrt(rho_j * sqrt(2pi)) * exp(-(1/4) * sum_j rho_j^2 * omega2[b, j])`,
    # written over all basis functions at once. A periodic basis holds one
    # harmonic index per column, whose weight is a Bessel function's.
    matern = v.matern
    function weights!(body, sigma_value, rho_value)
        if v.selected
            _rk_ast_hsgp_chosen_weights!(body, v, scalar, sigma_value, rho_value,
                options, bindings, taken)
        elseif matern
            # The Matérn kernel of smoothness `nu = spectrum[1]`:
            # `sigma * exp((c + sum_j log(rho_j) - (nu + d/2) * log(2nu + sum_j rho_j^2 * omega2[b, j])) / 2)`
            # with `c = spectrum[2]` (`_brm_hsgp_matern_log_constant`).
            push!(body.args, :(nu = spectrum[1]), :(d = size(omega2, 2)),
                scalar ?
                    :(log_amplitude = log($sigma_value) + (spectrum[2] + d * log($rho_value)) / 2) :
                    :(log_amplitude = log($sigma_value) + (spectrum[2] + sum(log.($rho_value))) / 2),
                scalar ?
                    :(spread = 2 * nu .+ $rho_value^2 .* vec(sum(omega2; dims=2))) :
                    :(spread = 2 * nu .+ omega2 * ($rho_value .^ 2)),
                :(weights = exp.(log_amplitude .- ((nu + d / 2) / 2) .* log.(spread))))
        elseif periodic
            cell = _rk_ast_hsgp_weight_cell(Val(:periodic), options, 1, bindings, taken)
            push!(body.args, :(weights = $(_rk_hsgp_plate(:(axes(omega2, 1)), :b,
                _rk_ast_hsgp_substitute(cell, Dict(:sigma => sigma_value, :rho => rho_value))))))
        elseif scalar
            push!(body.args,
                :(amplitude = $sigma_value * ($rho_value * sqrt(2pi))^(size(omega2, 2) / 2)),
                :(exponent = $rho_value^2 .* vec(sum(omega2; dims=2))),
                :(weights = amplitude .* exp.(-0.25 .* exponent)))
        else
            push!(body.args,
                :(amplitude = $sigma_value * prod(sqrt.($rho_value .* sqrt(2pi)))),
                :(exponent = omega2 * ($rho_value .^ 2)),
                :(weights = amplitude .* exp.(-0.25 .* exponent)))
        end
        push!(body.args, :(return weights))
    end
    body = Expr(:block)
    v.cyclic && push!(body.args, :(omega2 = $(_rk_ast_hsgp_cyclic_frequencies!(definitions,
        taken; v.empty))(basis[$(_RK_HSGP_BASIS_SLOTS.modes)],
        basis[$(_RK_HSGP_BASIS_SLOTS.width)], spectrum)))
    periodic || v.cyclic || push!(body.args,
        :(omega2 = $(_rk_ast_hsgp_frequencies!(definitions, taken; v.empty))(
        basis[$(_RK_HSGP_BASIS_SLOTS.modes)], basis[$(_RK_HSGP_BASIS_SLOTS.width)])))
    if predicted
        # Hyper-predicted scales arrive as one-element vectors.
        sigma_value, rho_value = :sigma, :rho
        sigma_by_group && (push!(body.args, :(sigma_value = sigma[1])); sigma_value = :sigma_value)
        rho_by_group && (push!(body.args, :(rho_value = rho[1])); rho_value = :rho_value)
        weights!(body, sigma_value, rho_value)
    elseif !by_group
        weights!(body, :sigma, :rho)
    elseif v.selected
        # One row of the selected kernel's weights per group, as
        # `_rk_ast_hsgp_chosen_weights!` (`rho` is one length scale per group,
        # the term being isotropic; no kernel of a grouped term is periodic).
        push!(body.args, :(nu = spectrum[1]), :(d = size(omega2, 2)),
            :(is_matern = spectrum[4] == 2 ? 1.0 : 0.0),
            :(frequencies = transpose(vec(sum(omega2; dims=2)))),
            :(scale = sigma .* (rho .* sqrt(2pi)).^(d / 2)),
            :(squared_exponential = scale .* exp.(-0.25 .* ((rho .^ 2) .* frequencies))),
            :(log_scale = log.(sigma) .+ (spectrum[2] .+ d .* log.(rho)) ./ 2),
            :(matern = exp.(log_scale .- ((nu + d / 2) / 2) .*
                log.(2 * nu .+ (rho .^ 2) .* frequencies))),
            :(spectra = is_matern .* matern .+ (1 - is_matern) .* squared_exponential),
            :(return spectra))
    elseif matern
        # One row of Matérn weights per group, as `weights!` (`rho` is one
        # length scale per group, the term being isotropic).
        push!(body.args, :(nu = spectrum[1]), :(d = size(omega2, 2)),
            :(frequencies = transpose(vec(sum(omega2; dims=2)))),
            :(log_scale = log.(sigma) .+ (spectrum[2] .+ d .* log.(rho)) ./ 2),
            :(spread = 2 * nu .+ (rho .^ 2) .* frequencies),
            :(spectra = exp.(log_scale .- ((nu + d / 2) / 2) .* log.(spread))),
            :(return spectra))
    else
        push!(body.args, periodic ? :(frequencies = transpose(omega2)) :
                :(frequencies = transpose(vec(sum(omega2; dims=2)))),
            periodic ? :(scale = sigma .* (rho .* sqrt(2pi)).^(1 / 2)) :
                :(scale = sigma .* (rho .* sqrt(2pi)).^(size(omega2, 2) / 2)),
            :(exponent = (rho .^ 2) .* frequencies),
            :(spectra = scale .* exp.(-0.25 .* exponent)), :(return spectra))
    end
    doc = v.selected ? @_rk_definition_doc("""
        The weight of each HSGP basis function under the kernel `spectrum` selects (its family
        `spectrum[4]`: 1 squared exponential, 2 Matérn$(v.cyclic ? ", 3 periodic" : "")): the square root of
        that covariance's spectral density at its frequency, for the marginal scale `sigma` and $(scalar ? "the length scale `rho`" : "one length scale per axis, `rho`")$(by_group ? " (one row per group)" : "").
        Each listed kernel's weights are computed and the selected kernel's kept exactly.""") :
        @_rk_definition_doc """
        The weight of each $(periodic ? "periodic " : matern ? "Matérn " : "")HSGP basis function: the square root of the covariance's
        spectral density at its frequency, for the marginal scale `sigma` and $(scalar ? "the length scale `rho`" : "one length scale per axis, `rho`")$(by_group ? " (one row per group)" : "")$(matern ? ", with the kernel's smoothness and log constant in `spectrum`" : "")."""
    scale_entry = _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", periodic ? "periodic" : "", _rk_hsgp_kernel_word(v),
            v.cyclic ? "with_periodic" : "",
            by_group ? "level" : "", predicted ? "predicted" : "", scalar ? "" : "axis",
            "spectral_scales"),
        Any[periodic ? :omega2 : :basis, :sigma, :rho, (matern ? (:spectrum,) : ())...],
        body; kernel=true, doc)
    scale_call = Expr(:call, scale_entry, held[periodic ? :omega2 : :basis], sigma, rho,
        (matern ? (held[:spectrum],) : ())...)

    one_axis = !_rk_dense_hsgp() && length(term.columns) == 1 && !v.latent
    if one_axis
        value_call = _rk_ast_hsgp_uniform_value_call!(definitions, term, taken, v, held,
            periodic, rho, z, scales; group_index, group_rows, multigroup, by_group, at,
            multiply, prescaled)
        return scale_call, value_call
    end

    body = Expr(:block)
    if periodic
        arguments = prescaled ? Any[:PHI, :z] : Any[:PHI, :scales, :z]
        values = prescaled ? Any[held[:PHI], z] : Any[held[:PHI], scales, z]
        # A multigroup coherence reads the frequencies beside `rho`.
        if multigroup !== nothing
            insert!(arguments, 2, :omega2)
            insert!(values, 2, held[:omega2])
        end
    else
        # The basis at the rows, composed here from the axes and the fitted
        # basis. A per-level projection reads each row's level.
        entry, formals, _ = _rk_ast_hsgp_basis_matrix!(definitions, term, taken, v, held[:basis])
        row_formals = Any[formal for formal in formals if formal !== :group_index]
        arguments = prescaled ? Any[row_formals..., :z] : Any[row_formals..., :scales, :z]
        values = Any[(held[formal] for formal in row_formals)...,
            (prescaled ? () : (scales,))..., z]
        push!(body.args, Expr(:(=), Expr(:tuple, :PHI, :omega2), Expr(:call, entry, formals...)))
    end
    # `cor=multigroup(...)`: the group weights of each basis frequency are
    # correlated by its multigroup coherence (src/level_correlation.jl), which
    # reads `rho`; the level-correlation emitter supplies the statement
    # (src/rk_structured.jl).
    zw = :z
    if multigroup !== nothing
        push!(arguments, :rho)
        push!(values, rho)
        weights_value = multigroup.weights
        if Meta.isexpr(weights_value, :block)
            statements = filter(x -> !(x isa LineNumberNode), weights_value.args)
            append!(body.args, statements[1:end-1])
            weights_value = last(statements)
        end
        push!(body.args, :(z_multigroup = $weights_value))
        zw = :z_multigroup
    end
    if group_index === nothing
        push!(body.args, prescaled ? :(value = PHI * z) : :(value = PHI * (scales .* z)))
        result = :value
        if at !== nothing
            push!(arguments, :row_index)
            push!(values, :row_index)
            result = :(value[row_index])
        end
        if multiply !== nothing
            push!(arguments, :multiplier)
            push!(values, :multiplier)
            result = :($result .* multiplier)
        end
        push!(body.args, Expr(:return, result))
    else
        push!(arguments, :group_index)
        push!(values, group_index)
        push!(body.args, prescaled ? :(scaled_z = $zw) : by_group ? :(scaled_z = $zw .* scales) :
            :(scaled_z = $zw .* transpose(scales)))
        # The same row-wise contraction as the scalar sum: gather the row's
        # group's mode weights, multiply by the row's basis, then reduce only
        # the mode axis.
        push!(body.args, :(rows = scaled_z[group_index, :]),
            :(value = vec(sum(PHI .* rows; dims=2))), :(return value))
    end
    if multigroup !== nothing
        append!(arguments, multigroup.formals)
        append!(values, multigroup.values)
    end
    doc = prescaled ? @_rk_definition_doc("""
        An HSGP term's value at each row: the basis `PHI` times the weighted basis
        coefficients `z`$(group_index === nothing ? ", `PHI * z`" :
            ", each row reading its group's coefficients")$(at === nothing ? "" : ", read at the observation rows `row_index`")$(multiply === nothing ? "" : ", times each row's `multiplier`").""") :
        @_rk_definition_doc """
        An HSGP term's value at each row: the basis `PHI` times the basis weights `scales`
        times the standardized coefficients `z`$(group_index === nothing ? ", `PHI * (scales .* z)`" :
            ", each row reading its group's weights")$(at === nothing ? "" : ", read at the observation rows `row_index`")$(multiply === nothing ? "" : ", times each row's `multiplier`")."""
    # The value graph is named for its basis and for how it reads the weights.
    # A periodic term's takes its prepared basis, where the other composes it,
    # so it is named apart and neither takes a serial beside the other.
    entry = _rk_ast_shared_definition!(definitions, taken,
        _rk_hsgp_name("brm_hsgp", (periodic ? ("periodic",) : _rk_hsgp_basis_words(v))...,
            multigroup !== nothing ? "multigroup" : group_index !== nothing ? "level" : "",
            by_group && !prescaled ? "scaled" : "", prescaled ? "weighted" : "", "value",
            at === nothing ? "" : "at_rows",
            multiply === nothing ? "" : "multiplied"),
        arguments, body; kernel=true, doc)
    scale_call, Expr(:call, entry, values...)
end

# One-axis non-latent HSGP value graph: evaluates strict finite uniform grids
# via `FourierTools.plan_czt` in O((n + M) log(n + M)) time and O(n + M) memory
# without materializing an n × M basis matrix, keeping every modifier
# (`extrapolate=:clamp`, `anchor=`, `rows=`, `orthogonal_to=`, `by=`, `at=`,
# `multiply=`, `cov_by`, `k=0`) and falling back cleanly to exact dense
# eigenfunctions for irregular, empty, or singleton axes.
function _rk_ast_hsgp_uniform_value_call!(definitions, term, taken, v, held,
        periodic::Bool, rho, z, scales; group_index=nothing, group_rows=nothing,
        multigroup=nothing, by_group::Bool=false, at=nothing, multiply=nothing,
        prescaled::Bool=false)
    body = Expr(:block)
    fitted_projection = !periodic && v.orthogonal !== nothing && v.fitted
    if periodic
        row_formals = Any[:axis]
        v.masked && push!(row_formals, :mask)
        push!(row_formals, :basis)
        arguments = prescaled ? Any[row_formals..., :z] : Any[row_formals..., :scales, :z]
        values = Any[(held[formal] for formal in row_formals)...,
            (prescaled ? () : (scales,))..., z]
        if multigroup !== nothing
            insert!(arguments, length(row_formals) + 1, :omega2)
            insert!(values, length(row_formals) + 1, held[:omega2])
        end
        if group_index === nothing
            prep = _rk_ast_hsgp_periodic_prepare!(definitions, taken)
            push!(body.args,
                :((use_czt, M, plan, shift, PHI, frequencies) = $prep(axis, basis)))
        else
            prep = _rk_ast_hsgp_grouped_periodic_prepare!(definitions, taken)
            push!(body.args,
                :((use_czt, M, grid_pos, plan, shift, PHI, frequencies) =
                    $prep(axis, basis, n_groups)))
        end
        if v.anchored
            push!(body.args,
                :(anchor = basis[3]),
                :(anchor_angles = frequencies .* anchor[1]),
                :(anchor_waves = vcat(cos.(anchor_angles), sin.(anchor_angles))))
        end
    else
        row_formals = Any[:X]
        v.masked && push!(row_formals, :mask)
        push!(row_formals, :basis)
        v.cyclic && push!(row_formals, :spectrum)
        v.orthogonal === :groups && push!(row_formals, :projection_groups)
        arguments = prescaled ? Any[row_formals..., :z] : Any[row_formals..., :scales, :z]
        values = Any[(held[formal] for formal in row_formals)...,
            (prescaled ? () : (scales,))..., z]
        pieces = Any[:modes, :center, :width]
        v.cyclic && push!(pieces, :period)
        v.clamped && push!(pieces, :lower, :upper)
        v.anchored && push!(pieces, :anchor)
        fitted_projection && append!(pieces,
            v.orthogonal === :groups ? (:group_projection,) :
            v.orthogonal === :intercept ? (:column_means,) :
            v.by_level ? (:axis_means, :column_means, :slopes) :
            (:axis_mean, :axis_ss, :column_means, :slopes))
        push!(body.args, Expr(:(=), Expr(:tuple, pieces...), :basis))
        x_eval = v.clamped ? :(clamp.(Float64.(X), lower[1], upper[1])) : :(Float64.(X))
        push!(body.args, :(x_eval = $x_eval))
        if v.cyclic
            if group_index === nothing
                prep = _rk_ast_hsgp_cyclic_prepare!(definitions, taken; v.empty)
                push!(body.args,
                    :((use_czt, is_periodic, M, plan, shift, PHI, omega2) =
                        $prep(x_eval, modes, center, width, period, spectrum)))
            else
                prep = _rk_ast_hsgp_grouped_cyclic_prepare!(definitions, taken; v.empty)
                push!(body.args,
                    :((use_czt, is_periodic, M, grid_pos, plan, shift, PHI, omega2) =
                        $prep(x_eval, modes, center, width, period, spectrum, n_groups)))
            end
        else
            if group_index === nothing
                prep = _rk_ast_hsgp_sine_prepare!(definitions, taken; v.empty)
                push!(body.args,
                    :((use_czt, plan, shift, PHI, omega2) = $prep(x_eval, modes, center, width)))
            else
                prep = _rk_ast_hsgp_grouped_sine_prepare!(definitions, taken; v.empty)
                push!(body.args,
                    :((use_czt, grid_pos, plan, shift, PHI, omega2) =
                        $prep(x_eval, modes, center, width, n_groups)))
            end
        end
        if v.anchored
            raw_anchor = v.cyclic ?
                _rk_ast_hsgp_cyclic_eigenfunctions!(definitions, taken; v.empty) :
                _rk_ast_hsgp_eigenfunctions!(definitions, taken; latent=false, v.empty)
            settings = v.cyclic ? (:modes, :center, :width, :period, :spectrum) :
                (:modes, :center, :width)
            anchor_x = v.clamped ? :(clamp.(transpose(anchor), transpose(lower), transpose(upper))) :
                :(transpose(anchor))
            push!(body.args, :((at_anchor, anchor_omega2) = $raw_anchor($anchor_x, $(settings...))))
        end
        if v.orthogonal === :groups && fitted_projection
            labels = v.masked ? :(ifelse.(mask .> 0, projection_groups[j],
                first(group_projection.levels[j]))) : :(projection_groups[j])
            push!(body.args, :(group_indices = $(_rk_hsgp_plate(:(1:length(projection_groups)), :j,
                :(return brm_level_indices($labels, group_projection.levels[j]))))))
        end
    end
    zw = :z
    if multigroup !== nothing
        push!(arguments, :rho)
        push!(values, rho)
        weights_value = multigroup.weights
        if Meta.isexpr(weights_value, :block)
            statements = filter(x -> !(x isa LineNumberNode), weights_value.args)
            append!(body.args, statements[1:end-1])
            weights_value = last(statements)
        end
        push!(body.args, :(z_multigroup = $weights_value))
        zw = :z_multigroup
    end
    if group_index === nothing
        push!(body.args, prescaled ? :(u = z) : :(u = scales .* z))
        if periodic
            push!(body.args,
                :(raw = use_czt ?
                    real.(shift .* (plan * complex.(u[1:M], -u[(M + 1):(2 * M)]))) :
                    PHI * u))
        elseif v.cyclic
            push!(body.args, :(raw = if use_czt
                if is_periodic
                    real.(shift .* (plan * complex.(u[1:M], -u[(M + 1):(2 * M)])))
                else
                    imag.(shift .* (plan * complex.(u, 0.0)))
                end
            else
                PHI * u
            end))
        else
            push!(body.args,
                :(raw = use_czt ?
                    imag.(shift .* (plan * complex.(u, 0.0))) :
                    PHI * u))
        end
        value = :raw
        if v.anchored
            push!(body.args, periodic ?
                :(shifted = raw .- sum(anchor_waves .* u)) :
                :(shifted = raw .- (at_anchor * u)[1]))
            value = :shifted
        end
        if v.masked
            push!(body.args, periodic ?
                :(kept = ifelse.(mask .!= 0, $value, 0.0)) :
                :(kept = mask .* $value))
            value = :kept
        end
        if v.orthogonal === :groups && fitted_projection
            offsets = _rk_hsgp_plate(:(1:length(projection_groups)), :j, Expr(:block,
                :(level_offset = group_projection.coefficients[j] * u),
                :(return level_offset[group_indices[j]])))
            push!(body.args, :(offsets = $offsets),
                :(projected = $value .- sum(offsets)))
            if v.masked
                push!(body.args, :(masked_projected = mask .* projected))
                value = :masked_projected
            else
                value = :projected
            end
        elseif v.orthogonal === :intercept && fitted_projection
            push!(body.args, :(centered = $value .- sum(column_means .* u)))
            if v.masked
                push!(body.args, :(masked_centered = mask .* centered))
                value = :masked_centered
            else
                value = :centered
            end
        elseif v.orthogonal === :linear && fitted_projection
            push!(body.args,
                :(axis_centered = Float64.(X) .- axis_mean),
                :(centered = $value .- sum(column_means .* u)),
                :(projected = axis_ss > 1e-12 ?
                    centered .- axis_centered .* sum(slopes .* u) : centered))
            value = :projected
        end
        result = value
        if at !== nothing
            push!(arguments, :row_index)
            push!(values, :row_index)
            result = :($value[row_index])
        end
        if multiply !== nothing
            push!(arguments, :multiplier)
            push!(values, :multiplier)
            result = :($result .* multiplier)
        end
        push!(body.args, Expr(:return, result))
    else
        push!(arguments, :group_index, :n_groups)
        push!(values, group_index, group_rows)
        push!(body.args, prescaled ? :(scaled_z = $zw) : by_group ? :(scaled_z = $zw .* scales) :
            :(scaled_z = $zw .* transpose(scales)))
        # Keep every `ReactiveKernels.plate` at top level of the `@kernel` body
        # (never inside an `if` branch) with a data-only extent that collapses to
        # `1:0` when `!use_czt`, so native RK, Enzyme, JAX `vmap`, and C++ all
        # lower the plates cleanly and skip all CZT work on irregular grids.
        push!(body.args, :(n_rows_czt = use_czt ? length(group_index) : 0))
        gather_grid = _rk_hsgp_plate(:(1:n_rows_czt), :i,
            :(return grid_vals[group_index[i], grid_pos[i]]))
        if periodic
            rows_czt = _rk_hsgp_plate(:(1:n_groups_czt), :g,
                :(return real.(shift .* (plan * complex.(scaled_z[g, 1:M], -scaled_z[g, (M + 1):(2 * M)])))))
            push!(body.args,
                :(n_groups_czt = use_czt ? n_groups : 0),
                :(grid_rows = $rows_czt),
                :(grid_vals = use_czt ? stack(grid_rows; dims=1) : zeros(Float64, 0, 0)),
                :(czt_raw = $gather_grid),
                :(dense_raw = use_czt ? zeros(Float64, 0) :
                    vec(sum(PHI .* scaled_z[group_index, :]; dims=2))),
                :(raw = use_czt ? czt_raw : dense_raw))
        elseif v.cyclic
            rows_per = _rk_hsgp_plate(:(1:n_groups_per), :g,
                :(return real.(shift .* (plan * complex.(scaled_z[g, 1:M], -scaled_z[g, (M + 1):(2 * M)])))))
            rows_sin = _rk_hsgp_plate(:(1:n_groups_sin), :g,
                :(return imag.(shift .* (plan * complex.(scaled_z[g, :], 0.0)))))
            push!(body.args,
                :(n_groups_per = (use_czt && is_periodic) ? n_groups : 0),
                :(n_groups_sin = (use_czt && !is_periodic) ? n_groups : 0),
                :(grid_rows_per = $rows_per),
                :(grid_rows_sin = $rows_sin),
                :(grid_vals = use_czt ?
                    (is_periodic ? stack(grid_rows_per; dims=1) : stack(grid_rows_sin; dims=1)) :
                    zeros(Float64, 0, 0)),
                :(czt_raw = $gather_grid),
                :(dense_raw = use_czt ? zeros(Float64, 0) :
                    vec(sum(PHI .* scaled_z[group_index, :]; dims=2))),
                :(raw = use_czt ? czt_raw : dense_raw))
        else
            rows_czt = _rk_hsgp_plate(:(1:n_groups_czt), :g,
                :(return imag.(shift .* (plan * complex.(scaled_z[g, :], 0.0)))))
            push!(body.args,
                :(n_groups_czt = use_czt ? n_groups : 0),
                :(grid_rows = $rows_czt),
                :(grid_vals = use_czt ? stack(grid_rows; dims=1) : zeros(Float64, 0, 0)),
                :(czt_raw = $gather_grid),
                :(dense_raw = use_czt ? zeros(Float64, 0) :
                    vec(sum(PHI .* scaled_z[group_index, :]; dims=2))),
                :(raw = use_czt ? czt_raw : dense_raw))
        end
        value = :raw
        if v.anchored
            push!(body.args, periodic ?
                :(anchor_offsets = scaled_z * anchor_waves) :
                :(anchor_offsets = vec(scaled_z * transpose(at_anchor))),
                :(shifted = raw .- anchor_offsets[group_index]))
            value = :shifted
        end
        if v.masked
            push!(body.args, periodic ?
                :(kept = ifelse.(mask .!= 0, $value, 0.0)) :
                :(kept = mask .* $value))
            value = :kept
        end
        if v.orthogonal === :groups && fitted_projection
            inner_gather = _rk_hsgp_plate(:(1:length(group_index)), :i,
                :(return level_mat[group_index[i], idx_j[i]]))
            offsets = _rk_hsgp_plate(:(1:length(projection_groups)), :j, Expr(:block,
                :(level_mat = scaled_z * transpose(group_projection.coefficients[j])),
                :(idx_j = group_indices[j]),
                :(return $inner_gather)))
            push!(body.args, :(offsets = $offsets),
                :(projected = $value .- sum(offsets)))
            if v.masked
                push!(body.args, :(masked_projected = mask .* projected))
                value = :masked_projected
            else
                value = :projected
            end
        elseif v.orthogonal === :intercept && fitted_projection
            push!(body.args,
                :(group_mean_offsets = vec(sum(scaled_z .* transpose(column_means); dims=2))),
                :(centered = $value .- group_mean_offsets[group_index]))
            if v.masked
                push!(body.args, :(masked_centered = mask .* centered))
                value = :masked_centered
            else
                value = :centered
            end
        elseif v.orthogonal === :linear && fitted_projection
            push!(body.args,
                :(axis_centered = Float64.(X) .- axis_means[group_index]),
                :(group_mean_offsets = vec(sum(scaled_z .* transpose(column_means); dims=2))),
                :(group_slope_offsets = vec(sum(scaled_z .* transpose(slopes); dims=2))),
                :(projected = ($value .- group_mean_offsets[group_index]) .-
                    axis_centered .* group_slope_offsets[group_index]))
            value = :projected
        end
        push!(body.args, Expr(:return, value))
    end
    if multigroup !== nothing
        append!(arguments, multigroup.formals)
        append!(values, multigroup.values)
    end
    doc = prescaled ? @_rk_definition_doc("""
        A one-axis HSGP term's value at each row: applies the basis directly to the
        weighted basis coefficients `z` via `FourierTools.plan_czt` on strict uniform
        grids without materializing an n × M matrix, falling back to dense eigenfunctions
        otherwise$(group_index === nothing ? "" : ", each row reading its group's coefficients")$(at === nothing ? "" : ", read at the observation rows `row_index`")$(multiply === nothing ? "" : ", times each row's `multiplier`").""") :
        @_rk_definition_doc """
        A one-axis HSGP term's value at each row: applies the basis directly to the basis
        weights `scales` times the standardized coefficients `z` via `FourierTools.plan_czt`
        on strict uniform grids without materializing an n × M matrix, falling back to
        dense eigenfunctions otherwise$(group_index === nothing ? "" : ", each row reading its group's weights")$(at === nothing ? "" : ", read at the observation rows `row_index`")$(multiply === nothing ? "" : ", times each row's `multiplier`")."""
    name = periodic ?
        _rk_hsgp_name("brm_hsgp", "periodic", v.masked ? "masked" : "",
            v.anchored ? "anchored" : "",
            multigroup !== nothing ? "multigroup" : group_index !== nothing ? "level" : "",
            by_group && !prescaled ? "scaled" : "", prescaled ? "weighted" : "", "value",
            at === nothing ? "" : "at_rows",
            multiply === nothing ? "" : "multiplied") :
        _rk_hsgp_name("brm_hsgp", v.empty ? "possibly_empty" : "", _rk_hsgp_basis_words(v)...,
            multigroup !== nothing ? "multigroup" : group_index !== nothing ? "level" : "",
            by_group && !prescaled ? "scaled" : "", prescaled ? "weighted" : "", "value",
            at === nothing ? "" : "at_rows",
            multiply === nothing ? "" : "multiplied", "axis")
    entry = _rk_ast_shared_definition!(definitions, taken, name, arguments, body;
        kernel=true, doc)
    Expr(:call, entry, values...)
end

# The weights of a kernel chosen by data (`cov = cov_by(…)`): each listed
# family's weights for `sigma_value` and `rho_value`, then the selected one's,
# blended by 0/1 factors of its family `spectrum[4]`. A factor of 1 keeps the
# selected weights exactly and one of 0 drops a finite other, so value and
# gradient are the selected kernel's on every backend, and no branch on the
# data enters the gradient. Each family's weights are the literal kernel's.
# The other families' inputs are kept finite: a non-Matérn column of the table
# holds Matérn 1/2's constants, and a sine code reads harmonic order 1.
function _rk_ast_hsgp_chosen_weights!(body, v, scalar, sigma_value, rho_value,
        options, bindings, taken)
    push!(body.args, :(nu = spectrum[1]), :(d = size(omega2, 2)),
        :(is_matern = spectrum[4] == 2 ? 1.0 : 0.0))
    if scalar
        push!(body.args, :(frequencies = vec(sum(omega2; dims=2))),
            :(amplitude = $sigma_value * ($rho_value * sqrt(2pi))^(d / 2)),
            :(exponent = $rho_value^2 .* frequencies),
            :(squared_exponential = amplitude .* exp.(-0.25 .* exponent)),
            :(log_amplitude = log($sigma_value) + (spectrum[2] + d * log($rho_value)) / 2),
            :(matern = exp.(log_amplitude .- ((nu + d / 2) / 2) .* log.(2 * nu .+ exponent))))
    else
        push!(body.args,
            :(amplitude = $sigma_value * prod(sqrt.($rho_value .* sqrt(2pi)))),
            :(exponent = omega2 * ($rho_value .^ 2)),
            :(squared_exponential = amplitude .* exp.(-0.25 .* exponent)),
            :(log_amplitude = log($sigma_value) + (spectrum[2] + sum(log.($rho_value))) / 2),
            :(matern = exp.(log_amplitude .- ((nu + d / 2) / 2) .* log.(2 * nu .+ exponent))))
    end
    sine = :(is_matern .* matern .+ (1 - is_matern) .* squared_exponential)
    if v.cyclic
        cell = _rk_ast_hsgp_substitute(
            _rk_ast_hsgp_weight_cell(Val(:periodic), options, 1, bindings, taken),
            Dict(:sigma => sigma_value, :rho => rho_value, :omega2 => :orders))
        push!(body.args, :(is_periodic = spectrum[4] == 3 ? 1.0 : 0.0),
            :(orders = is_periodic .* frequencies .+ (1 - is_periodic)),
            :(periodic = $(_rk_hsgp_plate(:(axes(omega2, 1)), :b, cell))),
            :(weights = is_periodic .* periodic .+ (1 - is_periodic) .* ($sine)))
    else
        push!(body.args, :(weights = $sine))
    end
    body
end

# -- From the flat form to a self-contained submodel --------------------------

_rk_ast_definition_named(definitions, name) = findlast(definition ->
    _rk_source_definition(definition).name === name, definitions)

# The docstring of a definition the emitter wrote, as it was handed in.
_rk_ast_definition_doc(definition) = _brm_is_doc(definition) ?
    _RKDefinitionDoc(definition.args[3], definition.args[2]) : nothing

# The names a statement defines: `a = …` or `(a, b) = …`.
_rk_ast_assigned(lhs::Symbol) = Symbol[lhs]
_rk_ast_assigned(lhs::Expr) = Symbol[a for a in lhs.args if a isa Symbol]

function _rk_ast_definition_formals(definition)
    inner = _brm_undoc(definition)
    Meta.isexpr(inner, :macrocall) &&
        (inner = last(filter(arg -> !(arg isa LineNumberNode), inner.args[2:end])))
    collect(Any, inner.args[1].args[2:end])
end

# `statements` hold a term in its flat form: its fitted basis, then the values
# its draw reads from it (the basis at the rows, the length-scale floor), then
# the draw. The values between move into the draw's submodel, which then takes
# what they read: the rows' axes, the mask, the fitted basis. The submodel is
# named `base`. A record member's submodel is called per `cell`, where each
# statement binds one name, so a pair of values is bound whole and then read by
# position. Returns the term's two statements.
function _rk_ast_enclose_hsgp!(definitions, taken, statements, first_new, id, base;
        cell::Bool=false, laws=nothing, extra_fitted=Expr[])
    fitted, derived, draw = first(statements), statements[2:end-1], last(statements)
    call = draw.args[3]
    callee, actuals = call.args[1], collect(Any, call.args[2:end])
    slot = _rk_ast_definition_named(definitions, callee)
    slot !== nothing && slot >= first_new || error(
        "RK backend: internal: smooth term `$id` has no effect definition of its own")
    effect = definitions[slot]
    deleteat!(definitions, slot)
    delete!(taken, callee)
    inner = _brm_undoc(effect)
    formals = collect(Any, inner.args[1].args[2:end])
    own = Symbol[name for statement in derived for name in _rk_ast_assigned(statement.args[1])]
    # An argument that passed one of those values in is now a local.
    bound = Dict{Symbol,Vector{Symbol}}()
    kept_formals, kept_actuals = Any[], Any[]
    for (formal, actual) in zip(formals, actuals)
        if actual isa Symbol && actual in own
            push!(get!(Vector{Symbol}, bound, actual), formal)
        else
            push!(kept_formals, formal)
            push!(kept_actuals, actual)
        end
    end
    replaced = Set{Symbol}(formal for names in values(bound) for formal in names)
    used = setdiff(_rk_source_symbols!(Set{Symbol}(), Any[inner]), replaced)
    # Each takes its plain name (`PHI`, `rho_floor`), free of the body's others.
    prefix = string(id, "_")
    renames = Dict{Symbol,Symbol}()
    for name in own
        text = string(name)
        plain = startswith(text, prefix) ? text[ncodeunits(prefix)+1:end] : text
        renames[name] = _rk_ast_fresh_name(plain, used)
        foreach(formal -> renames[formal] = renames[name], get(bound, name, Symbol[]))
    end
    # What they read from outside arrives as an argument, under the name the
    # graph that reads it gives it; a value the submodel already takes is read
    # under that argument.
    read_formals, read_actuals = Any[], Any[]
    prelude = Expr[]
    for statement in derived
        value = statement.args[2]
        graph = Meta.isexpr(value, :call) && value.args[1] isa Symbol ?
            _rk_ast_definition_named(definitions, value.args[1]) : nothing
        if graph === nothing
            # A piece read off a value of the term: one the submodel holds or
            # takes already, or the fitted value, which it then takes.
            held = merge(renames, Dict{Symbol,Symbol}(actual => formal
                for (formal, actual) in zip(Any[read_formals; kept_formals],
                    Any[read_actuals; kept_actuals]) if actual isa Symbol))
            for name in _rk_source_symbols!(Set{Symbol}(), value)
                text = string(name)
                haskey(held, name) || !startswith(text, prefix) && continue
                haskey(held, name) && continue
                push!(read_formals, _rk_ast_fresh_name(text[ncodeunits(prefix)+1:end], used))
                push!(read_actuals, name)
                held[name] = last(read_formals)
            end
            push!(prelude, Expr(:(=), _rk_rename_symbols(statement.args[1], renames),
                _rk_rename_symbols(value, held)))
            continue
        end
        names = _rk_ast_definition_formals(definitions[graph])
        arguments = Any[]
        for (i, actual) in enumerate(value.args[2:end])
            if actual isa Symbol && haskey(renames, actual)
                push!(arguments, renames[actual])
                continue
            end
            at = findfirst(isequal(actual), kept_actuals)
            if at !== nothing
                push!(arguments, kept_formals[at])
                continue
            end
            at = findfirst(isequal(actual), read_actuals)
            if at === nothing
                push!(read_formals, _rk_ast_fresh_name(string(get(names, i, :input)), used))
                push!(read_actuals, actual)
                at = length(read_formals)
            end
            push!(arguments, read_formals[at])
        end
        target = _rk_rename_symbols(statement.args[1], renames)
        computed = Expr(:call, value.args[1], arguments...)
        if cell && Meta.isexpr(target, :tuple)
            whole = _rk_ast_fresh_name("at_rows", used)
            push!(prelude, Expr(:(=), whole, computed))
            append!(prelude, (Expr(:(=), name, Expr(:ref, whole, i))
                for (i, name) in enumerate(target.args)))
        else
            push!(prelude, Expr(:(=), target, computed))
        end
    end
    # The rows' axes and mask come first, then the fitted basis.
    at = findfirst(isequal(fitted.args[1]), read_actuals)
    if at !== nothing
        push!(read_formals, popat!(read_formals, at))
        push!(read_actuals, popat!(read_actuals, at))
    end
    body = _rk_rename_symbols(inner.args[2], renames)
    name = _rk_ast_shared_definition!(definitions, taken, base,
        Any[read_formals; kept_formals], Expr(:block, prelude..., body.args...);
        doc=_rk_ast_definition_doc(effect))
    # An effect stated as its law (law era 3) hands its overlay to the
    # submodel its body moved into, renamed as the body was.
    if laws !== nothing && haskey(laws, callee)
        overlay = pop!(laws, callee)
        _rk_record_law!(laws, name, Any[_rk_rename_symbols(statement, renames)
            for statement in overlay.statements])
    end
    Expr[fitted, extra_fitted..., Expr(:call, :~, draw.args[2],
        Expr(:call, name, read_actuals..., kept_actuals...))]
end
