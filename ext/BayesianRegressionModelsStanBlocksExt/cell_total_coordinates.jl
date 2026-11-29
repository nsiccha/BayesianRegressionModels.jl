# Moved from src/cell_total_coordinates.jl: the definitions that use StanBlocks.

# ---- StanBlocks families -----------------------------------------------------
#
# `y` holds a cell's K − 1 coordinates. The law's arguments follow `family`
# and `total`; the first vector-valued one sizes the latent (its other
# arguments may be scalars or vectors of that length), as the authored law
# broadcasts over them.
StanBlocks.@deffun begin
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
