StanBlocks.@deffun begin
    # The level-dependent part of one reading's log likelihood at log mean `eta`,
    # with its first two derivatives in `eta` (constants in eta dropped).
    brm_count_reading_terms(y::int, eta::real, logphi::real, family::int)::vector[3] = begin
        out::vector[3]
        if family == 1
            mu = exp(eta)
            out[1] = y * eta - mu
            out[2] = y - mu
            out[3] = -mu
        else
            phi = exp(logphi)
            p = inv_logit(eta - logphi)
            out[1] = y * eta - (y + phi) * log_sum_exp(logphi, eta)
            out[2] = y - (y + phi) * p
            out[3] = -(y + phi) * p * (1. - p)
        end
        out
    end
    # Log density (up to a constant), slope and curvature of every level's
    # conditional at the standardized points `x`.
    brm_count_conditional_state(x::vector[groups], y::int[n], shift::vector[n],
                                logphi::vector[n], index::int[n], scale::real,
                                family::int)::matrix[groups, 3] = begin
        out = rep_matrix(0., groups, 3)
        for g in 1:groups
            out[g, 1] = -0.5 * x[g] * x[g]
            out[g, 2] = -x[g]
            out[g, 3] = -1.
        end
        for i in 1:n
            g = index[i]
            t = brm_count_reading_terms(y[i], shift[i] + scale * x[g], logphi[i], family)
            out[g, 1] += t[1]
            out[g, 2] += scale * t[2]
            out[g, 3] += scale * scale * t[3]
        end
        out
    end
end

StanBlocks.@deffun begin
    # One exact draw per level from its log-concave conditional: Newton mode,
    # tangents where the log density has dropped by about 1 on either side and
    # at the mode, then rejection from the piecewise-exponential hull. The hull
    # bounds the density for any tangent points of a concave log density, so the
    # draw is exact however accurately the points were located.
    brm_count_conditional_rng(y::int[n], shift::vector[n], logphi::vector[n], index::int[n],
                              scale::real, groups::int, family::int)::vector[groups] = begin
        m = rep_vector(0., groups)
        s = brm_count_conditional_state(m, y, shift, logphi, index, scale, family)
        for it in 1:200
            delta = -s[:, 2] ./ s[:, 3]
            if max(abs(delta)) < 1e-10
                break
            end
            trial = m + delta
            st = brm_count_conditional_state(trial, y, shift, logphi, index, scale, family)
            for k in 1:60
                worse = 0
                for g in 1:groups
                    if !(st[g, 1] >= s[g, 1] - 1e-12 * (1. + abs(s[g, 1])))
                        delta[g] = 0.5 * delta[g]
                        trial[g] = m[g] + delta[g]
                        worse = 1
                    end
                end
                if worse == 0
                    break
                end
                st = brm_count_conditional_state(trial, y, shift, logphi, index, scale, family)
            end
            m = trial
            s = st
        end
        width = 1. ./ sqrt(-s[:, 3])
        lo = m - 1.5 * width
        hi = m + 1.5 * width
        for it in 1:12
            sl = brm_count_conditional_state(lo, y, shift, logphi, index, scale, family)
            sh = brm_count_conditional_state(hi, y, shift, logphi, index, scale, family)
            for g in 1:groups
                if sl[g, 2] > 0.
                    lo[g] = fmax(lo[g] - (sl[g, 1] - s[g, 1] + 1.) / sl[g, 2], lo[g] - 4. * width[g])
                else
                    lo[g] = lo[g] - width[g]
                end
                if sh[g, 2] < 0.
                    hi[g] = fmin(hi[g] - (sh[g, 1] - s[g, 1] + 1.) / sh[g, 2], hi[g] + 4. * width[g])
                else
                    hi[g] = hi[g] + width[g]
                end
            end
        end
        sl = brm_count_conditional_state(lo, y, shift, logphi, index, scale, family)
        sh = brm_count_conditional_state(hi, y, shift, logphi, index, scale, family)
        z1::vector[groups]
        z2::vector[groups]
        u1::vector[groups]
        u2::vector[groups]
        w::matrix[groups, 3]
        for g in 1:groups
            if !(sl[g, 2] > 0. && sh[g, 2] < 0. && is_inf(sl[g, 1]) == 0 && is_inf(sh[g, 1]) == 0)
                reject("condition_groups: could not bracket the conditional mode of level ", g)
            end
            z1[g] = (s[g, 1] - s[g, 2] * m[g] - sl[g, 1] + sl[g, 2] * lo[g]) / (sl[g, 2] - s[g, 2])
            z2[g] = (sh[g, 1] - sh[g, 2] * hi[g] - s[g, 1] + s[g, 2] * m[g]) / (s[g, 2] - sh[g, 2])
            u1[g] = s[g, 1] + s[g, 2] * (z1[g] - m[g])
            u2[g] = s[g, 1] + s[g, 2] * (z2[g] - m[g])
            c = fmax(u1[g], u2[g])
            w[g, 1] = exp(u1[g] - c) / sl[g, 2]
            if abs(s[g, 2] * (z2[g] - z1[g])) < 1e-8
                w[g, 2] = exp(u1[g] - c) * (z2[g] - z1[g])
            else
                w[g, 2] = (exp(u2[g] - c) - exp(u1[g] - c)) / s[g, 2]
            end
            w[g, 3] = exp(u2[g] - c) / (-sh[g, 2])
        end
        out = m
        done = rep_array(0, groups)
        remaining = groups
        rounds = 0
        while remaining > 0
            rounds += 1
            if rounds > 1000
                reject("condition_groups: no draw accepted after 1000 proposals")
            end
            prop = out
            for g in 1:groups
                if done[g] == 0
                    v = uniform_rng(0., 1.) * (w[g, 1] + w[g, 2] + w[g, 3])
                    if v < w[g, 1]
                        prop[g] = z1[g] + log(uniform_rng(0., 1.)) / sl[g, 2]
                    elseif v < w[g, 1] + w[g, 2]
                        d = z2[g] - z1[g]
                        if abs(s[g, 2] * d) < 1e-8
                            prop[g] = z1[g] + uniform_rng(0., 1.) * d
                        else
                            prop[g] = z1[g] + log1p(uniform_rng(0., 1.) * expm1(s[g, 2] * d)) / s[g, 2]
                        end
                    else
                        prop[g] = z2[g] + log(uniform_rng(0., 1.)) / sh[g, 2]
                    end
                end
            end
            sp = brm_count_conditional_state(prop, y, shift, logphi, index, scale, family)
            for g in 1:groups
                if done[g] == 0
                    x = prop[g]
                    hull = fmin(fmin(sl[g, 1] + sl[g, 2] * (x - lo[g]), s[g, 1] + s[g, 2] * (x - m[g])),
                                sh[g, 1] + sh[g, 2] * (x - hi[g]))
                    if log(uniform_rng(0., 1.)) <= sp[g, 1] - hull
                        out[g] = x
                        done[g] = 1
                        remaining -= 1
                    end
                end
            end
        end
        out
    end
end
