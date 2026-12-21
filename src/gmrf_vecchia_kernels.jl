# Native workspaces have room for the largest pattern. The RK entry points
# own their scratch, of the padded bucket width. Use the same triangular
# loops and subtraction order for both, including the variance calculation.
const _BRM_VECCHIA_HELPERS = (
    :(function _svi_field_distance(east, north, i, j)
        return hypot(east[i] - east[j], north[i] - north[j])
    end),
    :(function _svi_field_gap(lag, i, j)
        return abs(lag[i] - lag[j])
    end),
    :(function _svi_field_back!(x, A, m)
        for row in 1:m
            i = m + 1 - row
            value = x[i]
            for k in (i + 1):m
                value -= A[k, i] * x[k]
            end
            x[i] = value / A[i, i]
        end
        return nothing
    end),
    # Pack the actual parents first, even when the spatial solve and
    # channel vector are padded. The last slot always holds the SD.
    :(function _svi_field_coefficients!(out, weights, sd, n, channel, c)
        for j in 1:n
            out[j] = weights[j]
        end
        for i in 1:(c - 1)
            offset = (n + 1) * i
            out[offset] = channel[i]
            for j in 1:n
                out[offset + j] = -channel[i] * weights[j]
            end
        end
        out[length(out)] = sd * channel[c]
        return nothing
    end),
    :(function _svi_field_row(weights, variance, count, L, c)
        channel = copy(L[c, :])
        _svi_field_back!(channel, L, c - 1)
        out = zeros((length(weights) + 1) * size(L, 1))
        _svi_field_coefficients!(out, weights, sqrt(variance), count, channel, c)
        return out
    end),
    :(function _svi_field_forward!(x, A, m)
        variance = 1.0
        for i in 1:m
            value = x[i]
            for k in 1:(i - 1)
                value -= A[i, k] * x[k]
            end
            x[i] = value / A[i, i]
            variance -= x[i]^2
        end
        return variance
    end),
    :(function _svi_field_cholesky!(A, m)
        # Keep the first bad pivot for the caller's domain check. Continue
        # on a safe diagonal so a rejected lane never takes sqrt(negative).
        pivot = 1.0
        for j in 1:m
            d = A[j, j]
            for k in 1:(j - 1)
                d -= A[j, k]^2
            end
            good = d > 0 && isfinite(d)
            if !good && pivot == 1.0
                pivot = d
            end
            root = sqrt(good ? d : 1.0)
            A[j, j] = root
            for i in (j + 1):m
                value = A[i, j]
                for k in 1:(j - 1)
                    value -= A[i, k] * A[j, k]
                end
                A[i, j] = value / root
            end
        end
        return pivot
    end),
    :(function _svi_field_system(matrix, cross)
        A = copy(matrix)
        b = copy(cross)
        m = length(b)
        pivot = _svi_field_cholesky!(A, m)
        variance = _svi_field_forward!(b, A, m)
        _svi_field_back!(b, A, m)
        return (b, variance, A, pivot)
    end),
    :(function _svi_field_solve(A, v)
        w = copy(v)
        m = length(w)
        _svi_field_forward!(w, A, m)
        _svi_field_back!(w, A, m)
        return w
    end),
)

for definition in _BRM_VECCHIA_HELPERS
    Core.eval(@__MODULE__, deepcopy(definition))
end

# Scalar contractions also used by a bucket of padded Vecchia conditionals.
# Keep the native subtraction and accumulation order, including for a single
# channel and for an empty parent list. Padding is never a real observation.
const _BRM_VECCHIA_KERNEL_DEFINITIONS = (
    sweep_row=:(function _svi_sweep_row(weights, variance, count, L, c)
        result = _svi_field_row(weights, variance, count, L, c)
        return result
    end),
    field_system=:(function _svi_field_pattern_solve(matrix, cross)
        result = _svi_field_system(matrix, cross)
        return result
    end),
    field_solve=:(function _svi_field_weight_solve(factor, v)
        result = _svi_field_solve(factor, v)
        return result
    end),
    field_kappa=:(function _svi_field_kappa(length_scale)
        kappa = sqrt(2.0) / length_scale
        result = (kappa, -kappa / length_scale)
        return result
    end),
    # A branch under vmap may evaluate both arms. Never call K₀ or K₁ at
    # zero. The explicit derivative of x K₁(x) avoids cancellation at small x.
    field_matern=:(function _brm_vecchia_matern(x)
        arg = x == 0 ? 1.0 : x
        result = x == 0 ? 1.0 : arg * besselk1(arg)
        return result
    end),
    field_matern_slope=:(function _brm_vecchia_matern_slope(x)
        arg = x == 0 ? 1.0 : x
        result = x == 0 ? 0.0 : -arg * besselk0(arg)
        return result
    end),
    field_time=:(function _svi_field_time(gap, length_scale)
        correlation = exp(-gap / length_scale)
        result = (correlation, correlation * gap / length_scale^2)
        return result
    end),
    # Padded parents are uncorrelated, with unit diagonal so that the
    # conditioning matrix stays positive definite. The cross term has no
    # diagonal. The same rule works for an entirely empty neighborhood.
    field_correlation=:(function _svi_field_correlation(space, time, active, diagonal)
        result = active ? space * time : (diagonal ? 1.0 : 0.0)
        return result
    end),
    field_slope=:(function _svi_field_slope(weight, space, dspace, time, dtime, active)
        dk = active ? weight * dspace * time : 0.0
        dt = active ? weight * space * dtime : 0.0
        result = (dk, dt)
        return result
    end),
    field_residual=:(function _svi_field_residual(residual, coefficient, parent, active)
        result = active ? residual - coefficient * parent : residual
        return result
    end),
    field_score=:(function _svi_field_score(residual, variance, active, owned)
        r = active ? residual : 0.0
        F = active ? variance : 1.0
        result = (owned ? r^2 : 0.0, r / F)
        return result
    end),
    field_parent=:(function _svi_field_parent(weight, score, residual, parent, active, owned)
        dx = active ? weight * score : 0.0
        db = (active && owned) ? residual * parent : 0.0
        result = (dx, db)
        return result
    end),
    # One pattern's sum of squares. Its log determinant and variance
    # derivative include owned channels only. Zero count also handles an
    # external-only pattern, which may have no derivative data at all.
    field_density=:(function _svi_field_density(q, count, variance)
        F = count == 0 ? 1.0 : variance
        s = count == 0 ? 0.0 : q / F
        result = (-(count * log(F) + s) / 2, (s - count) / (2 * F))
        return result
    end),
    field_normalizer=:(function _svi_field_normalizer(count, channels, logdet)
        result = -(count * logdet + count * channels * $(log(2pi)) / 2)
        return result
    end),
    # For b = K \ k, F = 1 - k'b and w = K \ v, where v is the
    # weight cotangent times divisor. Sum both directions of the full
    # parent matrix when contracting the second result with a slope.
    field_cross_bar=:(function _svi_field_cross_bar(w, divisor, variance_bar, b)
        result = w / divisor - 2 * variance_bar * b
        return result
    end),
    field_matrix_bar=:(function _svi_field_matrix_bar(w, divisor, variance_bar, b, other)
        result = variance_bar * b * other - w * other / divisor
        return result
    end),
    field_channel_bar=:(function _svi_field_channel_bar(previous, gradient, whitened)
        result = previous - gradient * whitened
        return result
    end),
)

for definition in _BRM_VECCHIA_KERNEL_DEFINITIONS
    Core.eval(@__MODULE__, deepcopy(definition))
end
