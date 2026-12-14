# Moved from src/cell_total_coordinates.jl: the definitions that use StanBlocks.

# ---- StanBlocks families -----------------------------------------------------
#
# `y` holds a cell's K − 1 coordinates. The law's arguments follow `family`
# and `total`; the first vector-valued one sizes the latent (its other
# arguments may be scalars or vectors of that length), as the authored law
# broadcasts over them.
StanBlocks.@deffun begin
    # Sizes are data even when an argument's entries read parameters.
    @inline brm_shares_count(a::vector[n], args...)::int = n
    @inline brm_shares_count(a::real, args...)::int = brm_shares_count(args...)

    # `log.(T)` from the coordinates and the total; a one-entry cell has no
    # coordinate (`sum_to_zero_constrain` of an empty vector is `[0.0]`).
    brm_shares_log_values(y::vector[m], total::real)::vector[m + 1] = begin
        z = sum_to_zero_constrain(y)
        log(total) - log_sum_exp(z) + z
    end
    brm_shares_values(y::vector[m], total::real)::vector[m + 1] =
        exp(brm_shares_log_values(y, total))

    # The density of the coordinates: the law at `T` plus
    # `sum(log(T)) - log(total)`.
    @lpxf brm_shares_lpdf(y::vector[m], family, total::real, a::vector[n], args...)::real = begin
        eta = brm_shares_log_values(y, total)
        density(family, exp(eta), a, args...) + sum(eta) - log(total)
    end
    brm_shares_lpdf(y::vector[m], family, total::real, a::real, b::vector[n], args...)::real = begin
        eta = brm_shares_log_values(y, total)
        density(family, exp(eta), a, b, args...) + sum(eta) - log(total)
    end
    # Pointwise, the cell's density spread over its coordinates (none in a
    # one-entry cell).
    brm_shares_lpdfs(y::vector[m], family, args...)::vector[m] =
        rep_vector(brm_shares_lpdf(y, family, args...) / max(m, 1), m)
    # The law conditioned on its sum has no draw in closed form; the latent's
    # size is all a draw supplies.
    brm_shares_rng(family, total::real, a::vector[n], args...)::vector[n - 1] = begin
        @stan_assert false "brm_shares_rng: a draw of a `shares(total)` cell latent is not built"
        rep_vector(0.0, n - 1)
    end
    brm_shares_rng(family, total::real, a::real, b::vector[n], args...)::vector[n - 1] = begin
        @stan_assert false "brm_shares_rng: a draw of a `shares(total)` cell latent is not built"
        rep_vector(0.0, n - 1)
    end

    # The total supplies evidence even when nobody reads the latent. Flat
    # coordinates plus this observation carry exactly the old joint density.
    @lpxf brm_shares_total_lpdf(residual::real, total::real, y::vector[m], family, args...)::real =
        brm_shares_lpdf(y, family, total + residual, args...)
    brm_shares_total_lpdfs(residual::real, total::real, y::vector[m], family, args...)::real =
        brm_shares_total_lpdf(residual, total, y, family, args...)
    brm_shares_total_rng(total::real, y::vector[m], family, args...)::real =
        sum(predictive(family, vector[m + 1], args...)) - total
end

StanBlocks.@deffun begin
    # The density of a simplex cell latent's coordinates: the Dirichlet at
    # `theta = softmax(sum_to_zero_constrain(y))` plus `sum(log(theta))`.
    @lpxf brm_cell_dirichlet_lpdf(y::vector[m], alpha::vector[n])::real = begin
        eta = brm_shares_log_values(y, 1.0)
        dirichlet_lpdf(exp(eta), alpha) + sum(eta)
    end
    brm_cell_dirichlet_lpdfs(y::vector[m], alpha::vector[n])::vector[m] =
        rep_vector(brm_cell_dirichlet_lpdf(y, alpha) / max(m, 1), m)
    # A draw: the coordinates of a Dirichlet draw.
    brm_cell_dirichlet_rng(alpha::vector[n])::vector[n - 1] = begin
        eta = log(dirichlet_rng(alpha))
        sum_to_zero_unconstrain(eta - mean(eta))
    end
    brm_cell_dirichlet_rng(vector[m], alpha::vector[n])::vector[m] =
        brm_cell_dirichlet_rng(alpha)
end

# A simplex cell latent whose concentration the model samples
# (src/cell_total_coordinates.jl, "The stick frame"): `y` holds the cell's
# K − 1 stick coordinates, the frame StanBlocks lowers `p::simplex ~
# dirichlet(a)` to for such a concentration and RKBRMI takes from
# ReparametrizableDistributions.
StanBlocks.@deffun begin
    # The simplex from the coordinates, through its log.
    brm_cell_stick_values(y::vector[m], alpha::vector[n])::vector[m + 1] =
        exp(dirichlet_stick_log_simplex(y, alpha))
    # The density of the coordinates: the Dirichlet with the map's Jacobian,
    # one term per stick, never the two apart.
    @lpxf brm_cell_stick_dirichlet_lpdf(y::vector[m], alpha::vector[n])::real =
        dirichlet_stick_lpdf(y, alpha)
    brm_cell_stick_dirichlet_lpdfs(y::vector[m], alpha::vector[n])::vector[m] =
        rep_vector(brm_cell_stick_dirichlet_lpdf(y, alpha) / max(m, 1), m)
    # The coordinate of a stick whose fraction has the logit `t`:
    # `log_inv_logit(s) / a - log1m_inv_logit(s) / b == t`. The left side
    # increases in `s` with a curvature of one sign, so Newton's iteration
    # converges from zero; it settles within 30 steps for concentrations from
    # 1e-6 to 1e4.
    brm_stick_coordinate(t::real, a::real, b::real)::real = begin
        s = 0.
        for iteration in 1:60
            s = s - (log_inv_logit(s) / a - log1m_inv_logit(s) / b - t) /
                (inv_logit(-s) / a + inv_logit(s) / b)
        end
        return s
    end
    # A draw: the coordinates of a Dirichlet draw. Its log weights are drawn
    # in log space (`log(gamma(a)) = log(gamma(a + 1)) + log(uniform) / a`),
    # so a concentration near zero gives finite coordinates.
    brm_cell_stick_dirichlet_rng(alpha::vector[n])::vector[n - 1] = begin
        lg = rep_vector(0., n)
        for k in 1:n
            lg[k] = log(gamma_rng(alpha[k] + 1, 1)) + log(uniform_rng(0, 1)) / alpha[k]
        end
        y = rep_vector(0., n - 1)
        rest = lg[n]
        b = alpha[n]
        for j in 1:(n - 1)
            k = n - j
            y[k] = brm_stick_coordinate(lg[k] - rest, alpha[k], b)
            rest = log_sum_exp(rest, lg[k])
            b = b + alpha[k]
        end
        return y
    end
end

# ---- StanBlocks families of the grouped entries ---------------------------------
#
# `y` holds every constrained group's coordinates, group after group; `ends`
# are the groups' inclusive ends among the entries; the law's arguments are
# already gathered onto the entries (or scalars). The coordinates carry no
# density of their own (`flat()`): the groups' residuals are observed, and
# their density given the coordinates is the law at the entries plus each
# group's `sum(log.(x)) - log(residual)`, so the pair has the joint density of
# the entries and their sums. Written as a latent with that density instead,
# the coordinates would read as a prior no likelihood reaches whenever nothing
# reads the completion, and StanBlocks would re-draw them, dropping what the
# residuals say about the law.
StanBlocks.@deffun begin
    brm_grouped_shares_values(y::vector[m], ends::int[G], totals::vector[G])::vector[m + G] = begin
        x = rep_vector(0., m + G)
        start = 1
        coordinate = 0
        for k in 1:G
            K = ends[k] - start + 1
            coordinates = rep_vector(0., K - 1)
            for j in 1:(K - 1)
                coordinates[j] = y[coordinate + j]
            end
            values = brm_shares_values(coordinates, totals[k])
            for j in 1:K
                x[start + j - 1] = values[j]
            end
            start = ends[k] + 1
            coordinate = coordinate + K - 1
        end
        return x
    end

    @lpxf brm_group_residuals_lpdf(r::vector[G], y::vector[m], family, ends::int[G],
                                   rows::int[N], args...)::real = begin
        x = brm_grouped_shares_values(y, ends, r)
        density(family, x, args...) + sum(log(x)) - sum(log(r))
    end
    # Group by group.
    brm_group_residuals_lpdfs(r::vector[G], y::vector[m], family, ends::int[G],
                              rows::int[N], args...)::vector[G] = begin
        x = brm_grouped_shares_values(y, ends, r)
        lp = pointwise(family, x, args...)
        out = rep_vector(0., G)
        start = 1
        for k in 1:G
            for j in start:ends[k]
                out[k] = out[k] + lp[j] + log(x[j])
            end
            out[k] = out[k] - log(r[k])
            start = ends[k] + 1
        end
        return out
    end
    # A new draw of the residuals: the groups' sums of new entries drawn from
    # the law (`rows`, the entries' row indices, sizes the draw).
    brm_group_residuals_rng(vector[G], y::vector[m], family, ends::int[G],
                            rows::int[N], args...)::vector[G] = begin
        draws = predictive(family, vector[N], args...)
        out = rep_vector(0., G)
        start = 1
        for k in 1:G
            for j in start:ends[k]
                out[k] = out[k] + draws[j]
            end
            start = ends[k] + 1
        end
        return out
    end
end

# SBBRMI's completion with group totals: `_sb_mi_response` with the missing
# entries split into free ones (`y_free`, the law as written) and the grouped
# ones' coordinates (`y_shares`), whose law the observed `residuals` carry
# (`brm_group_residuals`). Their values, free first, are the completion's
# missing entries `y_mis` in `Jmis` order.
_sb_mi_shares_response = StanBlocks.@slic begin
    n_free = num_elements(Jfree)
    n_shares = num_elements(Jgrp) - num_elements(residuals)
    y_free :: vector[n_free] ~ dummy()
    y_shares :: vector[n_shares] ~ flat()
    residuals ~ dummy()
    y_obs ~ dummy()
    y_mis = append_row(y_free, brm_grouped_shares_values(y_shares, ends, residuals))
    return mi_merge(y_obs, y_mis, Jobs, Jmis, num_elements(Jobs) + num_elements(Jmis))
end

# Observe the exact residual sum(T) - total at zero. This is a translation
# with unit Jacobian, so the density is the same at the authored total,
# including when that total depends on parameters. The predictive residual
# is the sum of new base-law draws minus the total, not a conditional T draw.
# Keep the coordinates outside this submodel so their public names stay fixed.
function BayesianRegressionModels._sb_shares_total_evidence(lhs, total, law)
    arguments = [Symbol(:argument, i) for i in 1:length(law.args)-1]
    body = Expr(:block, Expr(:call, :~, :residual,
        Expr(:call, first(law.args), :total, arguments...)))
    model = _sb_slic(body, NamedTuple(), @__MODULE__)
    bindings = Any[Expr(:kw, :residual, 0.0), Expr(:kw, :total, total)]
    append!(bindings, [Expr(:kw, name, value) for (name, value) in zip(arguments, law.args[2:end])])
    Expr(:call, :~, Symbol(lhs, :_evidence), Expr(:call, model, Expr(:parameters, bindings...)))
end
