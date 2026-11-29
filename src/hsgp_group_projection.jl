# Multi-factor projection of an HSGP basis. FixedEffects owns the numerical
# least-squares solver; BRM owns the fitted basis and its replay convention.
# The RK backend calls the fit from its data-only graph, never during emission.

_brm_hsgp_projection_columns(::Any) = ()
_brm_hsgp_projection_columns(value::NamedColumn) = (value,)
_brm_hsgp_projection_columns(value::Tuple) = filter(x -> x isa NamedColumn, value)

function _brm_hsgp_projection_groups(kw, n)
    columns = _brm_hsgp_projection_columns(get(kw, :orthogonal_to, nothing))
    groups = map(columns) do column
        values = _brm_axis_option_value(column)
        values isa AbstractVector || error(
            "hsgp: projection grouping `$(name(column))` must be a raw data vector")
        length(values) == n || throw(DimensionMismatch(
            "hsgp: projection grouping `$(name(column))` has $(length(values)) rows; the term has $n"))
        any(ismissing, values) && error(
            "hsgp: projection grouping `$(name(column))` contains missing levels")
        (; source=name(column), values)
    end
    groups
end

function _brm_hsgp_check_group_projection(orthogonal, kw; latent=false, space_periodic=false)
    orthogonal === :groups || return nothing
    latent && error("hsgp: grouping-factor projections require raw data axes")
    space_periodic && error(
        "hsgp: grouping-factor projections are available for exp-quad HSGPs; " *
        "the spatial × periodic term currently supports only `orthogonal_to=:intercept`")
    haskey(kw, :by) && error(
        "hsgp: a grouping-factor projection describes one shared field and cannot yet be combined with `by=`")
    nothing
end

"""
    brm_hsgp_group_projection_fit(PHI, groups; tol=1e-12, maxiter=10000)

Fit the joint projection of the columns of `PHI` onto the indicator spaces
of the row-aligned grouping vectors. The indicator spaces already contain
the intercept. Uses FixedEffects' matrix-free least-squares solver; no dense
indicator matrix or row-by-row projector is formed. Returned level labels
and coefficients are fitted values, reused on prediction rows.
"""
function brm_hsgp_group_projection_fit(PHI::AbstractMatrix, groups::Tuple;
                                       tol::Real=1e-12, maxiter::Integer=10000)
    n, B = size(PHI)
    n > 0 || error("hsgp: a grouping projection needs at least one fitted row")
    !isempty(groups) || error("hsgp: a grouping projection needs at least one factor")
    all(g -> length(g) == n && !any(ismissing, g), groups) || error(
        "hsgp: projection factors must be complete and aligned with the fitted basis rows")
    all(isfinite, PHI) || error("hsgp: cannot project a nonfinite basis")
    # Only observed levels have fitted coefficients. Categorical pools can
    # contain unused levels, which a frozen prediction must not silently add.
    levels = map(g -> _brm_fit_levels(collect(g)), groups)
    codes = map(_brm_apply_levels, levels, groups)
    first_rows = map(codes, levels) do index, labels
        first_row = zeros(Int, length(labels))
        for i in eachindex(index)
            iszero(first_row[index[i]]) && (first_row[index[i]] = i)
        end
        first_row
    end
    effects = [FixedEffects.FixedEffect(index) for index in codes]
    solver = FixedEffects.AbstractFixedEffectSolver{Float64}(effects, uweights(Float64, n), Val{:cpu})
    coefficients = map(labels -> Matrix{Float64}(undef, length(labels), B), levels)
    for b in axes(PHI, 2)
        column = collect(Float64, @view PHI[:, b])
        fitted, iterations, converged = FixedEffects.solve_coefficients!(column, solver; tol, maxiter)
        converged || error(
            "hsgp: grouping projection failed to converge for basis column $b after $iterations iterations")
        residual = copy(column)
        for (j, contribution) in enumerate(fitted)
            coefficients[j][:, b] = contribution[first_rows[j]]
            residual .-= contribution
        end
        # Check the property the model needs, independently of the solver's
        # convergence flag, on every factor including unbalanced designs.
        scale = max(1.0, maximum(abs, column))
        for (index, labels) in zip(codes, levels)
            sums = zeros(Float64, length(labels))
            counts = zeros(Int, length(labels))
            for i in eachindex(index)
                sums[index[i]] += residual[i]
                counts[index[i]] += 1
            end
            margin = maximum(abs, sums ./ counts)
            margin <= 100tol * scale || error(
                "hsgp: grouping projection left a mean residual $margin in basis column $b " *
                "(allowed $(100tol * scale)); the fitted basis was not accepted")
        end
    end
    (; orthogonal=:groups, levels, coefficients)
end

# Shared Stan/preparation reader. RK emits the same gathers and subtraction
# as graph operations, preserving its data-only fitted projection boundary.
_brm_hsgp_fit_projection(::Val{kind}, PHI, axes, by, groups) where {kind} =
    _brm_hsgp_projection_fit(kind, PHI, axes, by)
_brm_hsgp_fit_projection(::Val{:groups}, PHI, axes, by, groups) =
    brm_hsgp_group_projection_fit(PHI, groups)
_brm_hsgp_apply_projection(::Val{kind}, fit, PHI, axes, by, groups) where {kind} =
    _brm_hsgp_project(fit, PHI, axes, by)
_brm_hsgp_apply_projection(::Val{:groups}, fit, PHI, axes, by, groups) =
    _brm_hsgp_apply_group_projection(fit, PHI, groups)

function _brm_hsgp_apply_group_projection(projection, PHI, groups)
    length(groups) == length(projection.levels) || error("hsgp: projection factor count changed")
    all(g -> length(g) == size(PHI, 1), groups) || throw(DimensionMismatch(
        "hsgp: projection factors and prediction basis have different row counts"))
    out = Matrix{Float64}(PHI)
    for (group, levels, coefficients) in zip(groups, projection.levels, projection.coefficients)
        index = _brm_apply_levels(levels, group)
        out .-= coefficients[index, :]
    end
    out
end
