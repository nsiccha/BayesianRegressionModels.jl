# Moved from src/s2z_plan.jl: the definitions that use StanBlocks.

# S2Z Stan functions. The Helmert expansion is implicit (suffix sums, O(J));
# no dense contrast matrix is ever built or stored. Flat population directions
# (precision 0) contribute exactly 0.0 to the collapsed density; their omitted
# means are recovered from the prior conditional on the proper directions.
# (No docstrings here: docstring → @deffun AssertionError.)
StanBlocks.@deffun begin
    brm_s2z_deviations(z::matrix[jm1, m], tau::vector[m],
                       rho::matrix[j, m])::matrix[j, m] = begin
        out = rep_matrix(0., j, m)
        scale = rep_vector(1., j)
        u = rep_vector(0., j)
        w = rep_vector(0., j)
        suffix = 0.
        s = 1.
        k = 1
        for c in 1:m
            scale = 1.0 - rho[:, c] + rho[:, c] * tau[c]
            suffix = 0.
            for t in 1:jm1
                k = jm1 + 1 - t
                s = inv(sqrt(k * (k + 1)))
                suffix += z[k, c] * s
                u[k + 1] = suffix - (k + 1) * z[k, c] * s
            end
            u[1] = suffix
            w = u ./ scale
            out[:, c] = tau[c] * (w - rep_vector(mean(w), j))
        end
        out
    end

    # Group coordinates (`s2z_coordinates=:groups`): `w = s ./ tau.^c` is iid
    # N(0, 1) under the prior and `delta = tau * (w - mean(w))` has the exact
    # zero-sum N(0, tau^2 * P) law; `mean(w)` is the auxiliary dimension.
    brm_s2z_group_deviations(s::matrix[j, m], tau::vector[m],
                             c::matrix[j, m])::matrix[j, m] = begin
        out = rep_matrix(0., j, m)
        w = rep_vector(0., j)
        for col in 1:m
            w = s[:, col] .* exp(-c[:, col] * log(tau[col]))
            out[:, col] = tau[col] * (w - rep_vector(mean(w), j))
        end
        out
    end

    # Independent per-group N(0, tau^(2c)) cells, the J-dimensional standard
    # normal of `w` pulled back through `s = w .* tau.^c`.
    @lpxf brm_s2z_group_lpdf(s::matrix[j, m], tau::vector[m],
                            c::matrix[j, m])::real = begin
        lp = -0.5 * j * m * 1.8378770664093453
        for col in 1:m
            lp += -0.5 * dot_self(s[:, col] .* exp(-c[:, col] * log(tau[col]))) -
                sum(c[:, col]) * log(tau[col])
        end
        lp
    end

    brm_s2z_effects(r::matrix[j, m], mu::vector[m])::matrix[j, m] = begin
        out = r
        for c in 1:m
            out[:, c] = r[:, c] + rep_vector(mu[c], j)
        end
        out
    end

    # Contrast density: the pulled-back N(0, tau^2) on deviations, NOT an
    # N(0, I) pushforward. z enters only through r = deviations(z): the quad
    # -0.5*||r||^2/tau^2 plus the d-term normalizers -sum(log d) + log(mean d)
    # (brms's log_det_partial; the (J-1)*log(tau) cancels against the tau
    # normalizer). Endpoints check: rho = 0 gives N(z; 0, I), rho = 1 gives
    # N(z; 0, tau^2 I). An N(0, I) base here would silently rescale the
    # contrast prior variance to (tau/d)^2.
    @lpxf brm_s2z_contrast_lpdf(z::matrix[jm1, m], tau::vector[m],
                               rho::matrix[j, m])::real = begin
        r = brm_s2z_deviations(z, tau, rho)
        lp = -0.5 * jm1 * m * 1.8378770664093453
        scale = rep_vector(1., j)
        for c in 1:m
            scale = 1.0 - rho[:, c] + rho[:, c] * tau[c]
            lp += -0.5 * dot_self(r[:, c]) / square(tau[c]) - sum(log(scale)) +
                log(mean(scale))
        end
        lp
    end

    # Collapsed population density via Woodbury on the MxM capped system
    # H = S^-1 + B' diag(precision) B (always PD): flat directions carry
    # precision 0 and contribute exactly 0.0 without any index partition.
    @lpxf brm_s2z_theta_lpdf(theta::vector[p], tau::vector[m],
                             B::matrix[p, m], location::vector[p],
                             precision::vector[p], n_groups::int)::real = begin
        diff = theta - location
        Ddiff = precision .* diff
        H = diag_matrix(inv(square(tau) / n_groups)) + B' * diag_matrix(precision) * B
        LH = cholesky_decompose(H)
        u = B' * Ddiff
        w = mdivide_left_tri_low(LH, u)
        logdet_H = 2 * sum(log(diagonal(LH)))
        n_proper = 0
        logdet_V = 0.
        logdet_S = 0.
        quad = 0.
        for a in 1:p
            if precision[a] > 0.
                n_proper += 1
                logdet_V -= log(precision[a])
            end
        end
        if n_proper == 0
            return 0.
        end
        logdet_S = 2 * sum(log(tau)) - m * log(n_groups)
        quad = dot_product(Ddiff, diff) - dot_self(w)
        -0.5 * (n_proper * 1.8378770664093453 + logdet_H + logdet_S + logdet_V + quad)
    end

    # Omitted-mean recovery draw through the same Woodbury system: gain =
    # W - W B H^-1 B' D with W = S B' D. Flat population directions have
    # zero gain columns (they carry no information about the means).
    brm_s2z_recover_rng(theta::vector[p], tau::vector[m],
                        B::matrix[p, m], location::vector[p],
                        precision::vector[p], n_groups::int)::vector[m] = begin
        prior_var = square(tau) / n_groups
        diff = theta - location
        BD = B' * diag_matrix(precision)
        H = diag_matrix(inv(prior_var)) + BD * B
        W = diag_post_multiply(diag_pre_multiply(prior_var, B)', precision)
        HinvBD = mdivide_left_spd(H, BD)
        gain = W - W * B * HinvBD
        mhat = gain * diff
        cov = diag_matrix(prior_var) - gain * B * diag_matrix(prior_var)
        n_proper = 0
        for a in 1:p
            if precision[a] > 0.
                n_proper += 1
            end
        end
        if n_proper == 0
            return sqrt(prior_var) .* to_vector(normal_rng(rep_vector(0., m), 1.))
        end
        multi_normal_rng(mhat, cov)
    end
end

# Emits the S2Z block plus the predictor's remaining population columns and
# returns their summand `X*theta + Z*r (+ pop)`; `_sb_linear_predictor!` adds
# the predictor's other terms and assigns the target.
function _sb_emit_s2z!(stmts, data, target, plan; mod::Module=@__MODULE__)
    suffix = plan.target
    z = Symbol(plan.coordinates === :groups ? :s2z_level_ : :s2z_contrast_, suffix)
    tau = Symbol(:s2z_scale_, suffix)
    theta, r = Symbol(:s2z_theta_, suffix), Symbol(:s2z_deviation_, suffix)
    mu, beta = Symbol(:s2z_mean_, suffix), Symbol(:s2z_population_, suffix)
    b = Symbol(:s2z_effect_, suffix)
    idx, ng = Symbol(:s2z_group_, suffix), Symbol(:s2z_ng_, suffix)
    nk, np = Symbol(:s2z_nk_, suffix), Symbol(:s2z_np_, suffix)
    bn, loc, prec = Symbol(:s2z_B_, suffix), Symbol(:s2z_location_, suffix),
                    Symbol(:s2z_precision_, suffix)
    rhon, jm1 = Symbol(:s2z_rho_, suffix), Symbol(:s2z_jm1_, suffix)
    j, k, p = length(plan.levels), length(plan.columns), length(plan.absorbed)
    for (key, value) in (ng => j, jm1 => j - 1, nk => k, np => p, bn => plan.B,
                         loc => Float64[v.location for v in plan.prior_info],
                         prec => Float64[v.precision for v in plan.prior_info])
        data[key] = value
        key === ng || _sb_record_static!(data, key)
    end
    data[idx] = plan.indices
    _sb_record_preproc!(data, bn, PreprocEntry(:total_basis, copy(plan.B), plan.target, true))
    _sb_record_preproc!(data, idx, PreprocEntry(:group_index,
        (; levels=plan.levels, n_groups_key=ng), plan.group, true))
    data[rhon] = copy(plan.weights)
    _sb_record_preproc!(data, rhon, PreprocEntry(:s2z_weights,
        (; levels=plan.levels, rho=copy(plan.weights)), plan.group, true))
    prior = _sb_vector_positive_priors(_brm_total_scales, :tau, plan.scale_priors)
    push!(stmts, Expr(:call, :~, tau, _sb_configured_prior_call(prior, :n => nk)))
    if plan.coordinates === :groups
        push!(stmts, :($z::matrix[$ng, $nk] ~ brm_s2z_group($tau, $rhon)))
    else
        push!(stmts, :($z::matrix[$jm1, $nk] ~ brm_s2z_contrast($tau, $rhon)))
    end
    push!(stmts, :($theta::vector[$np] ~ brm_s2z_theta($tau, $bn, $loc, $prec, $ng)))
    push!(stmts, plan.coordinates === :groups ?
        :($r = brm_s2z_group_deviations($z, $tau, $rhon)) :
        :($r = brm_s2z_deviations($z, $tau, $rhon)))
    push!(stmts, :($mu = brm_s2z_recover_rng($theta, $tau, $bn, $loc, $prec, $ng)))
    push!(stmts, :($beta = $theta - $bn * $mu))
    push!(stmts, :($b = brm_s2z_effects($r, $mu)))
    zcols = Any[isnothing(c.source) ? :(rep_vector(1., num_elements($idx))) :
                _sb_shared_population_column!(data, c) for c in plan.columns]
    zn = Symbol(:s2z_Z_, suffix)
    push!(stmts, :($zn = $(Expr(:call, :hcat, zcols...))))
    xcols = Any[isnothing(plan.design.columns[c].source) ? :(rep_vector(1., num_elements($idx))) :
                _sb_shared_population_column!(data, plan.design.columns[c])
            for c in plan.absorbed]
    xn = Symbol(:s2z_X_, suffix)
    push!(stmts, :($xn = $(Expr(:call, :hcat, xcols...))))
    s2z_lp = :(rows_dot_product($r[$idx, :], $zn) + $xn * $theta)
    if !isempty(plan.remaining)
        remaining_cols = Any[isnothing(plan.design.columns[c].source) ? :(rep_vector(1., num_elements($idx))) :
                             _sb_shared_population_column!(data, plan.design.columns[c])
                         for c in plan.remaining]
        xn_rem, pop = Symbol(:X_, target), Symbol(:pop_, target)
        push!(stmts, :($xn_rem = $(Expr(:call, :hcat, remaining_cols...))))
        prior = _sb_population_prior_rhs(plan.remaining_priors; mod)
        kwargs = Expr(:parameters, Expr(:kw, :X, xn_rem),
            (Expr(:kw, key, value) for (key, value) in pairs(prior.kwargs))...)
        push!(stmts, Expr(:call, :~, pop, Expr(:call, prior.model, kwargs)))
        data[_SB_BINDINGS_KEY][pop] = (; role=:population_effect, logical=plan.target,
            family=nothing,
            population_columns=Tuple(plan.design.columns[c].label for c in plan.remaining),
            design_columns=Tuple(_sb_design_column_record(plan.design.columns[c])
                                 for c in plan.remaining))
        s2z_lp = :($s2z_lp + $pop)
    end
    block = S2ZEffectBlock(plan.target, plan.group, z, Symbol(tau, :_tau), theta, r, mu, b,
        beta, idx, ng, Tuple(c.label for c in plan.columns),
        Tuple(plan.design.columns[c].label for c in plan.absorbed),
        plan.B, copy(data[loc]), copy(data[prec]), copy(plan.weights), copy(plan.Z),
        plan.coordinates)
    data[_SB_BINDINGS_KEY][z] = (; role=:s2z_effect, logical=plan.target,
        family=:brm_s2z, s2z=block, column_ids=Tuple(plan.column_ids))
    data[_SB_BINDINGS_KEY][theta] = (; role=:population_effect, logical=plan.target,
        family=nothing, population_columns=block.population_columns)
    _sb_record_binding!(data, beta, :population_effect, plan.target)
    _sb_record_binding!(data, tau, :parameter, plan.target)
    s2z_lp
end
