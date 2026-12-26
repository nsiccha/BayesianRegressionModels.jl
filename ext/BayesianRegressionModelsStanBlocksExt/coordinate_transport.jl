# Moved from src/coordinate_transport.jl: the definitions that use StanBlocks.

"""
    brm_check_coordinate_transport(t, rk::RKBRMI, stan_model, u_rk; atol=1e-10, rtol=1e-10)

Confirm at the RK unconstrained point `u_rk` that both backends describe the
same physical parameter point: every paired constrained value agrees under its
`relation`, every correlation factor agrees as a whole matrix, including
its structurally fixed unit diagonal norm and zero upper triangle, every
simplex agrees as a whole vector of `K` elements, every centered block's
Stan effects equal `diag(tau) * L * z` computed from RK's own constrained
scales, correlation factor and standardized draws (times `sqrt(w)` of the
level's own mixing weight for a Student-t block), and every standardized
completion's Stan entries equal the values RK's own graph computes from its
draws, and every separated `car(...)` field's Stan areas equal the field RK's
own graph computes from its draws. The Stan point is
`brm_rk_point_to_stan(t, u_rk)`. `stan_model` is the compiled
`BridgeStan.StanModel` whose `param_unc_names` built `t`.
Returns `(; pairs::Int, factors::Int, simplexes::Int, centered::Int,
completions::Int, fields::Int, max_error::Float64)`: `pairs` counts checked elements
outside correlation factors, simplexes, centered blocks and standardized
completions, `factors` counts whole correlation matrices, `simplexes` whole
simplexes, `centered` whole centered blocks (all `K × G` effects),
`completions` whole standardized completion parts (all entries), `fields`
whole separated `car(...)` fields (all areas), and `max_error` is the largest absolute physical difference over these elements
and every matrix, simplex, effect and entry. Every
comparison must meet
`atol + rtol * max(abs(rk_value), abs(stan_value))`. Any disagreement is an error
naming the coordinate. Densities and gradients are not compared here.
"""
function brm_check_coordinate_transport(t::BRMCoordinateTransport, rk::RKBRMI,
        stan_model, u_rk::AbstractVector; atol::Real=1e-10, rtol::Real=1e-10)
    Vector{Symbol}(_rk_layout_coordinate_names(rk)) == t.rk_names || error(
        "brm_check_coordinate_transport: the RK layout no longer matches the transport")
    # BridgeStan names no coordinate as `[""]`, which `brm_coordinate_transport`
    # reads as none.
    _brm_stan_coordinate_names(BridgeStan.param_unc_names(stan_model)) == t.stan_names || error(
        "brm_check_coordinate_transport: the Stan model's unconstrained names " *
        "do not match the transport")
    u = Vector{Float64}(u_rk)
    rk_values = _rk_constrained_values(rk, u)
    # A standardized completion's values are RK graph values, not parameters,
    # and so is a separated field.
    completion_names = Tuple(unique([Symbol[b.value for b in t.completions];
        Symbol[p.address.value for p in t.pairs if p.relation === :bounded_completion]]))
    completion_values = isempty(completion_names) ? (;) :
        _rk_value_reader(rk, completion_names)(u)
    field_values = isempty(t.fields) ? (;) :
        _rk_value_reader(rk, Tuple(b.value for b in t.fields))(u)
    stan_u = brm_rk_point_to_stan(t, u)
    stan_values = BridgeStan.param_constrain(stan_model, stan_u)
    stan_index = Dict{String,Int}(String(n) => i
        for (i, n) in enumerate(BridgeStan.param_names(stan_model)))
    stan_value(name) = begin
        haskey(stan_index, name) || error(
            "brm_check_coordinate_transport: Stan constrained value `$name` is absent")
        stan_values[stan_index[name]]
    end
    max_error = 0.0
    function compare(what, a, b)
        err = abs(a - b)
        err <= atol + rtol * max(abs(a), abs(b)) || error(
            "brm_check_coordinate_transport: $what disagrees: RK $a, Stan $b")
        max_error = max(max_error, err)
    end
    checked = 0
    for pair in t.pairs
        if pair.relation === :bounded_completion
            rk_value = _brm_rk_value_entry(completion_values[pair.address.value], pair.rk_index)
            compare("bounded completion `$(pair.rk)` / `$(pair.stan_value)`", rk_value,
                stan_value(pair.stan_value))
            checked += 1
            continue
        end
        pair.relation in (:cholesky, :simplex, :centered, :shares, :grouped_shares,
            :completion, :car_separated) && continue
        value = _brm_rk_declaration_value(rk_values, pair.rk_declaration)
        rk_value = isempty(pair.rk_index) ? value : _brm_rk_value_entry(value, pair.rk_index)
        compare("$(pair.address) (`$(pair.rk)` / `$(pair.stan_value)`)", rk_value,
            _brm_physical(Val(pair.relation), stan_value(pair.stan_value)))
        checked += 1
    end
    # A `T::shares(total)` cell latent: both sides sample the same coordinates,
    # so its values are compared, RK's against Stan's transformed parameter
    # (the carrier's name without `_coordinates`), cell after cell.
    shares = unique((pair.rk_declaration, first(split(pair.stan_value, ".")))
        for pair in t.pairs if pair.relation === :shares)
    if !isempty(shares)
        tp_values = BridgeStan.param_constrain(stan_model, stan_u; include_tp=true)
        tp_names = String.(BridgeStan.param_names(stan_model; include_tp=true))
        for (declaration, carrier) in shares
            stem = chopsuffix(carrier, "_coordinates")
            stan_T = tp_values[findall(n -> startswith(n, stem * "."), tp_names)]
            rk_T = reduce(vcat, _brm_rk_declaration_value(rk_values, declaration); init=Float64[])
            length(rk_T) == length(stan_T) || error(
                "brm_check_coordinate_transport: cell latent `$declaration` has " *
                "$(length(rk_T)) RK values and $(length(stan_T)) Stan values `$stem`")
            for (k, (a, b)) in enumerate(zip(rk_T, stan_T))
                compare("cell latent `$declaration` value $k (`$stem`)", a, b)
                checked += 1
            end
        end
    end
    # A `mi(x)::shares(total, rows)` completion: its free and grouped entries
    # on RK against Stan's missing entries `<column>_y_mis`, in that order.
    completions = unique((pair.rk_declaration, first(split(pair.stan_value, ".")))
        for pair in t.pairs if pair.relation === :grouped_shares)
    if !isempty(completions)
        tp_values = BridgeStan.param_constrain(stan_model, stan_u; include_tp=true)
        tp_names = String.(BridgeStan.param_names(stan_model; include_tp=true))
        for (declaration, carrier) in completions
            stem = chopsuffix(carrier, "_y_shares") * "_y_mis"
            stan_mis = tp_values[findall(n -> startswith(n, stem * "."), tp_names)]
            # Nothing reads the completion: Stan draws its missing entries in
            # generated quantities, and the shared coordinates are all there is.
            isempty(stan_mis) && continue
            scope, part = rsplit(String(declaration), '.'; limit=2)
            free = Symbol(scope, ".y_free")
            grouped = _brm_rk_declaration_value(rk_values, declaration)
            # Non-centered, the draws are the entries' coordinates.
            if part == "z_shares"
                value = Symbol(scope, ".y_shares")
                reader = _rk_value_reader(rk, (value,))
                grouped = reader(u)[value]
            end
            # The free entries: sampled, standardized (RK computes their
            # values from the draws), or none.
            free_values = any(p -> p.rk_declaration === free, t.pairs) ?
                _brm_rk_declaration_value(rk_values, free) :
                haskey(completion_values, free) ? completion_values[free] : Float64[]
            rk_mis = vcat(free_values, grouped)
            length(rk_mis) == length(stan_mis) || error(
                "brm_check_coordinate_transport: completion `$scope` has " *
                "$(length(rk_mis)) RK and $(length(stan_mis)) Stan missing entries `$stem`")
            for (k, (a, b)) in enumerate(zip(rk_mis, stan_mis))
                compare("completion `$scope` missing entry $k (`$stem`)", a, b)
                checked += 1
            end
        end
    end
    factors = simplexes = centered = standardized = fields = 0
    for factor in t.correlations
        L = _brm_rk_declaration_value(rk_values, factor.rk_declaration)
        haskey(factor, :rk_index) && (L = L[factor.rk_index...])
        size(L) == (factor.K, factor.K) || error(
            "brm_check_coordinate_transport: RK factor `$(factor.rk_declaration)` " *
            "has size $(size(L)), expected $((factor.K, factor.K))")
        for i in 1:factor.K, j in 1:factor.K
            name = _brm_stan_factor_name(factor, i, j)
            compare("correlation factor $name", L[i, j], stan_value(name))
        end
        factors += 1
    end
    for block in t.simplexes
        x = _brm_rk_declaration_value(rk_values, block.rk_declaration)
        column = get(block, :column, nothing)
        column === nothing || (x = x[:, column])
        length(x) == block.K || error(
            "brm_check_coordinate_transport: RK simplex `$(block.rk_declaration)` " *
            "has $(length(x)) elements, expected $(block.K)")
        for i in 1:block.K
            compare("simplex $(block.stan_carrier)[$i]", x[i],
                stan_value(string(block.stan_carrier, ".", i)))
        end
        simplexes += 1
    end
    for block in t.centered
        z = _brm_rk_declaration_value(rk_values, block.rk_declaration)
        tau = _brm_centered_scales(block, map(block.rk_scale_values) do (declaration, index)
            value = _brm_rk_declaration_value(rk_values, declaration)
            isempty(index) ? value : value[index...]
        end)
        L = !isnothing(block.known_L) ? block.known_L :
            isnothing(block.rk_L) ? Matrix{Float64}(I, block.K, block.K) :
            _brm_rk_declaration_value(rk_values, block.rk_L)
        w = isnothing(block.rk_mixing_declaration) ? nothing :
            _brm_rk_declaration_value(rk_values, block.rk_mixing_declaration)
        for h in 1:block.G, k in 1:block.K
            effect = tau[k] * sum(L[k, j] * z[block.rk_level[h], j] for j in 1:k)
            isnothing(w) || (effect *= sqrt(w[block.rk_level[h]]))
            compare("centered effect `$(block.stan_values[k, h])`", effect,
                stan_value(block.stan_values[k, h]))
        end
        centered += 1
    end
    # A standardized completion: the values RK computes from its draws against
    # Stan's entries, every entry of every part.
    for block in t.completions
        y = completion_values[block.value]
        length(y) == length(block.stan_values) || error(
            "brm_check_coordinate_transport: completion `$(block.target)` has " *
            "$(length(y)) RK values `$(block.value)` and $(length(block.stan_values)) " *
            "Stan entries `$(block.stan_carrier)`")
        for (k, name) in enumerate(block.stan_values)
            compare("completion `$(block.target)` entry `$name`", y[k], stan_value(name))
        end
        standardized += 1
    end
    # A separated field: the field RK computes from its draws against Stan's
    # field, area by area.
    for block in t.fields
        phi = field_values[block.value]
        length(phi) == length(block.stan) || error(
            "brm_check_coordinate_transport: separated `car($(block.area))` has " *
            "$(length(phi)) RK areas `$(block.value)` and $(length(block.stan)) Stan areas")
        for (j, name) in enumerate(block.stan)
            compare("separated `car($(block.area))` area $j (`$name`)", phi[j], stan_value(name))
        end
        fields += 1
    end
    (; pairs=checked, factors, simplexes, centered, completions=standardized, fields, max_error)
end

# One backend's log density at a point, with its own copy of the gradient: a
# problem may write every gradient into one buffer. A backend that raises there
# (Stan rejects a point by raising) has no density at the point: `NaN`, with the
# message kept for the report.
function _brm_density_at(evaluate, n)
    try
        value, gradient = evaluate()
        (; value=Float64(value), gradient=collect(Float64, gradient), message="")
    catch err
        err isa InterruptException && rethrow()
        (; value=NaN, gradient=fill(NaN, n), message=" (" * sprint(showerror, err) * ")")
    end
end

_brm_finite(density) = isfinite(density.value) && all(isfinite, density.gradient)
_brm_relative_error(a::Real, b::Real) = abs(a - b) / max(1.0, abs(b))
_brm_relative_error(a, b) =
    maximum(abs, a .- b; init=0.0) / max(1.0, maximum(abs, b; init=0.0))

"""
    brm_backend_agreement(t, rk_problem, stan_model, points;
        value_rtol=1e-8, gradient_rtol=1e-8, state_rtol=1e-12, extreme=1e3)
        -> (; agree, value_error, gradient_error, state_error, n_points, n_compared, detail)

Do both backends give the same log density and gradient? `rk_problem` is
[`rk_logdensity_problem`](@ref) of the `RKBRMI`, `stan_model` the compiled
`BridgeStan.StanModel` of the `SBBRMI`, and `t` their
[`brm_coordinate_transport`](@ref). `points` holds unconstrained points in RK's
coordinates, for example `brm_start(rk, (;); base=:prior_median)` plus noise.

At each point Stan's normalized log density with Jacobian and its gradient are
moved into RK's coordinates and compared with RK's. Then RK is evaluated at a
far point, the first compared one times `extreme` (a zero coordinate becomes
`extreme`), and again at that first point: an evaluation must leave nothing
behind that changes a later one.

The result is a report; a disagreement does not throw. `agree` is `true` when
every check below passed, and `detail` says in words which did not (`""`
otherwise):

- **Log density**: `value_error`, the largest `abs(rk - stan) / max(1, abs(stan))`,
  is at most `value_rtol`.
- **Gradient**: `gradient_error`, the largest difference of a coordinate over
  `max(1, maximum(abs, rk_gradient))`, is at most `gradient_rtol`.
- **Repeated evaluation**: `state_error`, the same two measures for RK before
  and after the far point, is at most `state_rtol`.
- **Finite at the same points**: a point where only one backend has a finite
  log density and gradient is a disagreement. A backend that raises an error at
  a point, as Stan does to reject it, is not finite there. A point where neither
  is finite is not compared.
- **Something compared**: without any compared point the backends do not agree,
  and the three errors are `NaN`.

`n_points` counts the points and `n_compared` those compared.
[`brm_check_coordinate_transport`](@ref) checks the parameters themselves.
"""
function brm_backend_agreement(t::BRMCoordinateTransport, rk_problem, stan_model, points;
        value_rtol::Real=1e-8, gradient_rtol::Real=1e-8, state_rtol::Real=1e-12,
        extreme::Real=1e3)
    rk(u) = _brm_density_at(length(u)) do
        LogDensityProblems.logdensity_and_gradient(rk_problem, u)
    end
    stan(u) = _brm_density_at(length(u)) do
        BridgeStan.log_density_gradient(stan_model, u; propto=false, jacobian=true)
    end
    problems = String[]
    value_error, gradient_error, state_error = 0.0, 0.0, NaN
    n_points, n_compared = 0, 0
    first_compared, skipped = nothing, ""
    for point in points
        n_points += 1
        u = collect(Float64, point)
        ours, theirs = rk(u), stan(brm_rk_point_to_stan(t, u))
        expected = brm_stan_logdensity_to_rk(t, u, theirs.value)
        finite = _brm_finite(ours)
        if finite != _brm_finite(theirs)
            push!(problems, "point $n_points: only $(finite ? "RK" : "Stan") is finite " *
                "(log density $(ours.value) on RK$(ours.message), " *
                "$expected on Stan$(theirs.message))")
        elseif finite
            n_compared += 1
            first_compared === nothing && (first_compared = (; index=n_points, u, density=ours))
            value_error = max(value_error, _brm_relative_error(ours.value, expected))
            gradient_error = max(gradient_error, _brm_relative_error(
                brm_stan_gradient_to_rk(t, u, theirs.gradient), ours.gradient))
        elseif isempty(skipped)
            skipped = "; at point $n_points the log density is $(ours.value) on " *
                "RK$(ours.message) and $expected on Stan$(theirs.message)"
        end
    end
    if first_compared === nothing
        value_error = gradient_error = NaN
        push!(problems, "no point has a finite log density and gradient on both backends" * skipped)
    else
        value_error <= value_rtol || push!(problems,
            "the log densities differ by up to $value_error (tolerance $value_rtol)")
        gradient_error <= gradient_rtol || push!(problems,
            "the gradients differ by up to $gradient_error (tolerance $gradient_rtol)")
        (; index, u, density) = first_compared
        rk(extreme .* ifelse.(iszero.(u), 1.0, u))
        again = rk(u)
        state_error = max(_brm_relative_error(again.value, density.value),
            _brm_relative_error(again.gradient, density.gradient))
        state_error <= state_rtol || push!(problems,
            "RK's log density or gradient at point $index changed by $state_error after " *
            "an evaluation at a far point (tolerance $state_rtol)$(again.message)")
    end
    (; agree=isempty(problems), value_error, gradient_error, state_error,
       n_points, n_compared, detail=join(problems, "; "))
end
