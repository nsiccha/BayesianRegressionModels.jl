module BayesianRegressionModelsAlgebraOfVegaExt

using AlgebraOfVega
using BayesianRegressionModels
using Statistics

const BRM = BayesianRegressionModels

const COLORS = ["#0B7BEC", "#E67E22", "#16877A", "#984EA3"]
const BANDS = [:q05 => :q95, :q10 => :q90, :q25 => :q75]
const BANDS_PROBS = [0.9, 0.8, 0.5]

# The axis label with the intervals the bands hold: `Response (95/80/50% HDI)`.
# Bands whose masses or kind the caller does not state stay unnamed.
function _interval_label(label, probs, how)
    (isnothing(probs) || isnothing(how)) && return label
    haskey(_INTERVAL_KINDS, how) || throw(ArgumentError(
        "Posterior plot: `how` must be `:hdi` or `:eti` (got `$how`)."))
    percent(p) = (v = round(100p; digits=2); isinteger(v) ? string(Int(v)) : string(v))
    string(label, " (", join(percent.(probs), "/"), "% ", _INTERVAL_KINDS[how], ")")
end
const _INTERVAL_KINDS = (; hdi="HDI", eti="ETI")

"""
Posterior quantile ribbons; these are not automatically predictive intervals.
`probs` and `how` (`:hdi` or `:eti`) state what the `bands` hold, for the axis
label and the tooltip. `series` (`_conditional_series`) draws one coloured
ribbon per level of `:series`.
"""
function posteriorplot(curves; x=:time, ylabel="Response", title="",
                       observations=nothing, observed_y=:response, logscale=false,
                       xlabel="Observation", bands=BANDS,
                       probs=bands == BANDS ? BANDS_PROBS : nothing,
                       how=bands == BANDS ? :eti : nothing,
                       observation_markersize=7, series=nothing)
    ylabel = _interval_label(ylabel, probs, how)
    ribbon = data(curves) * mapping(x => xlabel, :q50 => ylabel) *
        _series_color(series) * lineribbon(; bands, probs, point=:median)
    layers = isnothing(observations) ? ribbon : ribbon +
        data(observations) * mapping(x => xlabel, observed_y => ylabel) *
        visual(Scatter; color="#252525", opacity=0.65, markersize=observation_markersize)
    layers * config(width=620, height=320, title=title,
        scales=scales(; Y=(; scale=logscale ? log10 : identity),
                      _series_palette(series)...))
end

"""Coordinates versus hyperparameters, with an independently scaled panel per pair."""
function coordinateplot(rows; title="", logx=true, opacity=0.12, markersize=8)
    data(rows) * mapping(:hyperparameter => "Hyperparameter position",
        :coordinate => "Coordinate position"; col=:parameter, row=:basis_label,
        color=:basis_label => "Basis") * visual(Scatter; opacity, markersize) *
        config(width=260, height=190, title=title,
            facet=(; linkxaxes=:none, linkyaxes=:none),
            scales=scales(X=(; scale=logx ? log10 : identity),
                          Color=(; palette=COLORS)))
end

"""Compare centering profiles without knowing a model's carrier names."""
function centerednessplot(rows; title="Selected centeredness", compare=false,
                          xlabel="Basis frequency")
    axes = compare ? mapping(:basis => xlabel,
        :centeredness => "Centeredness"; col=:predictor, color=:configuration => "Selection") :
        mapping(:basis => xlabel, :centeredness => "Centeredness";
                color=:predictor => "GP")
    (data(rows) * axes * visual(Lines; linewidth=2) +
     data(rows) * axes * visual(Scatter; markersize=5)) *
        config(width=compare ? 460 : 760, height=300, title=title,
               axis=(; limits=(nothing, (0, 1))),
               scales=scales(Color=(; palette=COLORS)))
end

"""Normalize display values per whole curve, never per disconnected segment."""
function loss_plot_rows(rows, normalization)
    normalization in (:none, :minmax) || throw(ArgumentError(
        "Loss plot normalization must be :none or :minmax"))
    normalization == :none && return rows
    key(r) = (get(r, :configuration, nothing), r.predictor, r.basis_label)
    ranges = Dict{Any,Tuple{Float64,Float64}}()
    for r in rows
        ismissing(r.loss) || !isfinite(r.loss) || begin
            low, high = get(ranges, key(r), (Float64(r.loss), Float64(r.loss)))
            ranges[key(r)] = (min(low, r.loss), max(high, r.loss))
        end
    end
    map(rows) do r
        value = if ismissing(r.loss) || !isfinite(r.loss)
            r.loss
        else
            low, high = ranges[key(r)]
            high == low ? 0.0 : (r.loss - low) / (high - low)
        end
        merge(r, (; raw_loss=r.loss, loss=value))
    end
end

"""Candidate losses supplied by the selector, with optional per-curve display normalization.

`normalization=:minmax` maps each (configuration, predictor, basis) curve to
[0,1], preserving `raw_loss` and leaving the input unchanged. Constant curves
map to zero; missing/nonfinite values remain missing/nonfinite. Only curve
shape and minima should be compared after normalization, not absolute losses.
"""
function lossplot(rows; ylabel=nothing, title="Centering objective", configurations=false,
                  normalization=:none, ylimits=nothing)
    rows = loss_plot_rows(rows, normalization)
    ylabel = isnothing(ylabel) ? (normalization == :minmax ?
        "Loss (per-curve min–max [0, 1])" : "Loss") : ylabel
    axes = configurations ? mapping(:centeredness => "Candidate centeredness", :loss => ylabel;
        col=:configuration, row=:predictor, color=:basis_label => "Basis", group=:segment) :
        mapping(:centeredness => "Candidate centeredness", :loss => ylabel;
                col=:predictor, color=:basis_label => "Basis", group=:segment)
    data(rows) * axes *
        visual(Lines; linewidth=2) * config(width=460, height=300, title=title,
            axis=(; limits=(nothing, ylimits)),
            facet=(; linkyaxes=:none), scales=scales(Color=(; palette=COLORS)))
end

function BRM.brm_posteriorplot(draws::AbstractMatrix; x=axes(draws, 2),
        probs=[0.95, 0.8, 0.5], kwargs...)
    length(x) == size(draws, 2) || throw(DimensionMismatch(
        "Posterior plot x values must match the output elements (matrix columns)"))
    all(p -> isfinite(p) && 0 < p < 1, probs) || error(
        "Posterior interval probabilities must lie strictly between zero and one")
    !isempty(probs) && issorted(probs; rev=true) || error(
        "Posterior interval probabilities must be nonempty and ordered outermost first")
    haskey(kwargs, :how) && throw(ArgumentError(
        "A posterior plot of a draws matrix draws equal-tailed intervals and takes no `how`"))
    bands = [Symbol(:lower_, i) => Symbol(:upper_, i) for i in eachindex(probs)]
    interval_names = Tuple(Iterators.flatten((first(b), last(b)) for b in bands))
    rows = map(eachindex(x)) do i
        values = view(draws, :, i)
        all(isfinite, values) || error("Posterior plot has non-finite values at element $i")
        intervals = Tuple(Iterators.flatten((quantile(values, (1-p)/2),
                                             quantile(values, (1+p)/2)) for p in probs))
        merge((; x=x[i], q50=quantile(values, 0.5)), NamedTuple{interval_names}(intervals))
    end
    posteriorplot(rows; x=:x, bands, probs, how=:eti, kwargs...)
end

BRM.brm_posteriorplot(curves::AbstractVector{<:NamedTuple}; kwargs...) =
    posteriorplot(curves; kwargs...)

function BRM.brm_posteriorplot(d::BRM.BRMDescriptor, draws::AbstractMatrix, names;
        logical::Symbol, role=nothing, ylabel=string(logical), kwargs...)
    BRM.brm_posteriorplot(BRM.brm_output_draws(d, draws, names; logical, role);
                         ylabel, kwargs...)
end

function BRM.brm_ppcplot(d::BRM.BRMDescriptor, draws::AbstractMatrix;
        problem, seed::Integer, response::Symbol, x=nothing,
        ylabel=string(response), kwargs...)
    predicted = BRM.brm_predictive_draws(d, draws; problem, seed)
    haskey(predicted, response) || error("No predictive output for response $response")
    y = BRM.column_data(d.plan.parent, response)
    y isa AbstractVector || error("PPC overlay needs a vector response")
    xs = isnothing(x) ? collect(eachindex(y)) : collect(x)
    length(xs) == length(y) || throw(DimensionMismatch("PPC x and observations differ"))
    BRM.brm_posteriorplot(getproperty(predicted, response); x=xs,
        observations=(; x=xs, response=y), ylabel, kwargs...)
end

BRM.brm_pairplot(rows::AbstractVector{<:NamedTuple}; kwargs...) =
    coordinateplot(rows; kwargs...)

function BRM.brm_pairplot(gp::NamedTuple; bases=axes(gp.coordinates, 2), kwargs...)
    rows = [(; basis_label="Basis $(lpad(b, 2, '0'))",
              parameter=axis == 0 ? "Marginal SD" : "Length scale $(axis)",
              hyperparameter=axis == 0 ? gp.marginal_sd[i] : gp.length_scales[i, axis],
              coordinate=gp.coordinates[i, b])
            for b in bases for axis in 0:size(gp.length_scales, 2)
            for i in axes(gp.coordinates, 1)]
    all(row -> isfinite(row.coordinate), rows) || error(
        "Pair plot contains non-finite transformed coordinates; inspect the diagnostic finite mask")
    coordinateplot(rows; kwargs...)
end

function BRM.brm_pairplot(d::BRM.BRMDescriptor, draws::AbstractMatrix, names;
        predictor::Symbol, term::Symbol, centeredness=nothing, kwargs...)
    gp = BRM.hsgp_coordinate_draws(d, draws, names; predictor, term, centeredness)
    BRM.brm_pairplot(gp; kwargs...)
end

BRM.brm_centerednessplot(rows; kwargs...) = centerednessplot(rows; kwargs...)
BRM.brm_centering_lossplot(rows; kwargs...) = lossplot(rows; kwargs...)

"""Local prototype: actual coordinate gradients, with unlinked axes in every facet."""
function BRM.brm_gradientplot(rows; title="Coordinate–gradient diagnostic",
                              opacity=0.25, markersize=8)
    data(rows) * mapping(:coordinate => "Coordinate position",
        :gradient => "Log-density gradient"; col=:configuration, row=:basis_label,
        color=:basis_label => "Basis") * visual(Scatter; opacity, markersize) *
        config(width=300, height=210, title=title,
            facet=(; linkxaxes=:none, linkyaxes=:none),
            scales=scales(Color=(; palette=COLORS)))
end

# ---- conditional effects ---------------------------------------------------
#
# One-call ribbons over `brm_conditional_draws` / `brm_contrast_draws` /
# `brm_slope_draws` results. Summaries come from the single core helper
# `brm_summarize_draws`, so plot bands and printed tables agree by
# construction; the reference line on comparisons is a plain two-point
# `Lines` layer rather than a special mark, so it translates on every
# backend the ribbon does.

function _conditional_x_column(result, by, what)
    haskey(result, :grid) && haskey(result, :draws) || error(
        "Conditional plot needs a `brm_conditional_draws` / " *
        "`brm_slope_draws` result (a NamedTuple with `grid` and `draws`).")
    column = if by !== :auto
        by
    else
        focal = get(result, :focal, nothing)
        focals = focal isa Symbol ? [focal] :
            focal isa AbstractVector ? collect(focal) : Symbol[]
        length(focals) == 1 || error(
            "Conditional plot needs `by=` naming the x-axis grid column " *
            "($what records $(length(focals)) focal columns).")
        only(focals)
    end
    haskey(result.grid, column) || error(
        "Conditional plot x-axis `$column` is not a grid column. Grid " *
        "columns are $(Tuple(keys(result.grid))).")
    column
end

# The curves of a grid that holds several rows at one x: one per combination of
# the other columns that differ there. Returns each row's `labels`, the curves'
# `levels` in grid order and the legend's `title`, or `nothing` for one curve.
function _conditional_series(grid::NamedTuple, x_column::Symbol)
    xs = grid[x_column]
    allunique(xs) && return nothing
    at_x = Dict{Any,Vector{Int}}()
    foreach(i -> push!(get!(at_x, xs[i], Int[]), i), eachindex(xs))
    names = Tuple(name for (name, column) in pairs(grid)
                  if name !== x_column && column isa AbstractVector &&
                     length(column) == length(xs) &&
                     any(rows -> !allequal(view(column, rows)), values(at_x)))
    isempty(names) && return nothing
    columns = map(name -> _level_labels(grid[name]), names)
    labels = length(names) == 1 ? only(columns) :
        [join((string(name, " = ", column[i]) for (name, column) in zip(names, columns)), ", ")
         for i in eachindex(xs)]
    (; labels, levels=unique(labels), title=join(names, ", "))
end

# Short labels that still tell every pair of values apart.
_level_labels(values) = string.(values)
function _level_labels(values::AbstractVector{<:AbstractFloat})
    distinct = length(unique(values))
    for digits in 3:16
        labels = string.(round.(values; sigdigits=digits))
        length(unique(labels)) == distinct && return labels
    end
    string.(values)
end

_series_color(::Nothing) = mapping()
_series_color(series) = mapping(color=:series => sorter(series.levels) => series.title)
# The package palette while it has a colour per curve, else the renderer's own.
_series_palette(::Nothing) = (;)
_series_palette(series) =
    length(series.levels) <= length(COLORS) ? (; Color=(; palette=COLORS)) : (;)
_series_row(::Nothing, _i) = (;)
_series_row(series, i) = (; series=series.labels[i])

function _conditional_rows(draws::AbstractMatrix, xs, series; probs, how)
    length(xs) == size(draws, 2) || throw(DimensionMismatch(
        "Conditional plot x values must match the grid elements " *
        "(matrix columns)"))
    summaries = BRM.brm_summarize_draws(draws; probs, how)
    bands = [Symbol(:lower_, k) => Symbol(:upper_, k)
             for k in eachindex(probs)]
    rows = [merge(summaries[i], (; x=xs[i]), _series_row(series, i))
            for i in eachindex(summaries, xs)]
    rows, bands
end

function _conditional_ribbon(result::NamedTuple, x_column;
                             probs=[0.95, 0.8, 0.5], how=:hdi,
                             ylabel="Response", kwargs...)
    series = _conditional_series(result.grid, x_column)
    rows, bands = _conditional_rows(result.draws, result.grid[x_column], series;
                                    probs, how)
    posteriorplot(rows; x=:x, bands, probs, how, ylabel, series, kwargs...)
end

function BRM.brm_predictionsplot(cond::NamedTuple; by=:auto,
        probs=[0.95, 0.8, 0.5], how=:hdi, ylabel="Response", kwargs...)
    x_column = _conditional_x_column(cond, by, "conditional draws")
    _conditional_ribbon(cond, x_column; probs, how, ylabel, kwargs...)
end

function BRM.brm_slopesplot(slope::NamedTuple; by=:auto,
        probs=[0.95, 0.8, 0.5], how=:hdi, ylabel=nothing, kwargs...)
    haskey(slope, :wrt) || error(
        "Slope plot needs a `brm_slope_draws` result (a NamedTuple with " *
        "`grid`, `draws`, and `wrt`).")
    x_column = _conditional_x_column(slope, by, "slope draws")
    label = isnothing(ylabel) ? "Slope wrt $(slope.wrt)" : ylabel
    _conditional_ribbon(slope, x_column; probs, how, ylabel=label, kwargs...)
end

function BRM.brm_comparisonsplot(contrast::NamedTuple; x_by,
        probs=[0.95], how=:hdi, ylabel=nothing,
        xlabel="Grid", title="")
    for key in (:draws, :labels, :pairs, :how, :subgrid, :n_sub)
        haskey(contrast, key) || error(
            "Comparison plot needs a `brm_contrast_draws` result " *
            "(missing `$key`).")
    end
    haskey(contrast.subgrid, x_by) || error(
        "Comparison plot x-axis `$x_by` is not a subgrid column. Subgrid " *
        "columns are $(Tuple(keys(contrast.subgrid))).")
    contrast.how in (:diff, :ratio) || error(
        "Comparison plot needs `how` `:diff` or `:ratio` (got " *
        "$(repr(contrast.how))).")
    xs = contrast.subgrid[x_by]
    length(contrast.labels) == length(contrast.pairs) || throw(DimensionMismatch(
        "Comparison plot labels and pairs disagree."))
    summaries = BRM.brm_summarize_draws(contrast.draws; probs, how)
    bands = [Symbol(:lower_, k) => Symbol(:upper_, k)
             for k in eachindex(probs)]
    n_sub = contrast.n_sub
    length(summaries) == length(contrast.pairs) * n_sub || throw(DimensionMismatch(
        "Comparison plot draws do not factor into pairs × $n_sub sub-cells."))
    series = _conditional_series(contrast.subgrid, x_by)
    rows = map(eachindex(summaries)) do i
        pair, cell = cld(i, n_sub), mod1(i, n_sub)
        merge(summaries[i], (; x=xs[cell], pair=contrast.labels[pair]),
              _series_row(series, cell))
    end
    null = contrast.how === :diff ? 0.0 : 1.0
    reference = [(; x, y=null, pair=label)
                 for label in contrast.labels for x in unique(xs)]
    label = _interval_label(isnothing(ylabel) ?
        (contrast.how === :diff ? "Difference" : "Ratio") : ylabel, probs, how)
    ribbon = data(rows) * mapping(:x => xlabel, :q50 => label;
                                  col=:pair => "Comparison") *
        _series_color(series) * lineribbon(; bands, probs, point=:median)
    null_layer = data(reference) * mapping(:x => xlabel, :y => label;
                                           col=:pair => "Comparison") *
        visual(Lines; linewidth=1.5, linestyle=:dash)
    (ribbon + null_layer) * config(width=320, height=300, title=title,
        scales=scales(; _series_palette(series)...))
end

end
