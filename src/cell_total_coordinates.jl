# ---- Cell latents with a given total: `T::shares(total) ~ Law(…)` ------------
#
# In a `@plate` cell, `T::shares(land[s]) ~ LogNormal(location, scale)` declares
# a positive latent that sums to `land[s]` in every draw, with `LogNormal` as
# its law on that surface. The sampler moves the K − 1 isometric coordinates
# `y` of the shares `T ./ total`, the coordinates Stan's `simplex[K]` uses:
#
#     T = exp.(log(total) - logsumexp(z) .+ z),    z = sum_to_zero_constrain(y).
#
# The density of `y` is the law's at `T` plus `sum(log.(T)) - log(total)`: the
# joint of `T` and its total, conditioned on `sum(T) == total`, in these
# coordinates. Write `T = total .* w`: the surface element of `y -> T` is
# `total^(K - 1)` times that of `y -> w`, which Stan's simplex transform adds as
# `sum(log.(w))` up to a constant; together `sum(log.(T)) - log(total)`. For a
# total from data this retains the total's evidence about the law's parameters:
# there is no division by the marginal density of that total. For a total
# that is a model value, the law of `T` and the
# total's own law both act on the total (snag `exact-sum-constr-7ba55c76`, user
# decisions `18wcqyi`, `10kbiuy` and `1a5fvjo`).
#
# The typed left-hand side is rewritten, before the formula is parsed, into
# internal law keywords `_brm_bijection = :shares, _brm_total = total` that the
# backends read. SBBRMI declares `y` as flat per-cell coordinates
# `<name>_coordinates` (K − 1 per cell) and observes the total through the
# joint density below. It binds `<name>` to the mapped values, the
# cell local the rest of the cell reads. RKBRMI declares `<name>` as one joint
# latent per cell whose law, `_BRMShares`, carries this geometry (the
# ReactiveKernels extension).

# The bijections a cell latent's typed left-hand side names.
const _BRM_CELL_BIJECTIONS = (:shares,)

# `@plate` cells' `name::shares(total) ~ Law(args…)` become `name ~ Law(args…;
# _brm_bijection = :shares, _brm_total = total)`, and the per-entry law
# `name::shares(total) .~ Law.(args…)` becomes `name .~ Law.(args…,
# _brm_bijection = :shares, _brm_total = total)`, which `_brm_cell_draw` lowers
# to the same draw; everything else is unchanged. The latent has an entry per
# entry of the law's arguments, so in 0.3.0 its law is the dotted one: the
# syntax pass refuses the undotted `~` with that spelling (`julia_cells.jl`).
function _brm_desugar_cell_bijections(x)
    x isa Expr || return x
    _is_brm_plate(x) && return Expr(x.head, map(_brm_desugar_plate_loop, x.args)...)
    Expr(x.head, map(_brm_desugar_cell_bijections, x.args)...)
end
_brm_desugar_plate_loop(x) = Meta.isexpr(x, :for, 2) ?
    Expr(:for, x.args[1], _brm_desugar_cell_body(x.args[2])) : x
_brm_desugar_cell_body(x) = Meta.isexpr(x, :block) ?
    Expr(:block, map(_brm_desugar_cell_statement, x.args)...) : _brm_desugar_cell_statement(x)

function _brm_desugar_cell_statement(x)
    _brm_is_cell_dirichlet(x) && return _brm_desugar_cell_dirichlet(x)
    Meta.isexpr(x, :call, 3) && x.args[1] in (:~, :.~) && Meta.isexpr(x.args[2], :(::), 2) ||
        return x
    dotted = x.args[1] === :.~
    name, type = x.args[2].args
    law = x.args[3]
    if dotted
        _brm_is_broadcast_call(law) || error(
            "@brm: `$(x.args[2]) .~ $law` draws each entry from its law: write the law " *
            "dotted, `$(x.args[2]) .~ LogNormal.(location, scale)`")
        law = Expr(:call, law.args[1], law.args[2].args...)
    end
    name isa Symbol || error(
        "@brm: a typed left-hand side `$(x.args[2])` names a cell latent and its " *
        "bijection, `T::shares(total) ~ …`; `$name` is not a bare name")
    bijection = Meta.isexpr(type, :call) ? first(type.args) : type
    bijection in _BRM_CELL_BIJECTIONS || error(
        "@brm: `$name::$type` names no bijection of a cell latent; the typed " *
        "left-hand side takes " * join(("`$b(total)`" for b in _BRM_CELL_BIJECTIONS), ", ") *
        " (`T::shares(total) ~ LogNormal(…)`: positive, summing to `total` in every draw)")
    Meta.isexpr(type, :call) && length(type.args) == 2 || error(
        "@brm: `$name::$type` takes the total the latent sums to: `$name::shares(total)`")
    Meta.isexpr(law, :call) || error(
        "@brm: `$name::$type ~ $law` needs a law call such as `LogNormal(location, scale)`")
    keywords = (Expr(:kw, :_brm_bijection, QuoteNode(bijection)), Expr(:kw, :_brm_total, type.args[2]))
    dotted && return Expr(:call, :.~, name,
        Expr(:., law.args[1], Expr(:tuple, law.args[2:end]..., keywords...)))
    Expr(:call, :~, name, Expr(:call, law.args..., keywords...))
end

# The authored spelling of a cell latent through a bijection, for listings and
# messages: `name ~ Law(args…; _brm_bijection = :shares, _brm_total = t)` is
# `name::shares(t) ~ Law(args…)`, its dotted form `name::shares(t) .~
# Law.(args…)`, and a simplex latent `name ~ Dirichlet(…)`. Any other
# expression is returned as it is.
_brm_cell_resugar(x) = x
function _brm_cell_resugar(x::Expr)
    (isxcall(x, :~) || isxcall(x, :.~)) && length(x.args) == 3 || return x
    lhs, law = x.args[2], x.args[3]
    dotted = _brm_is_broadcast_call(law)
    spec = _brm_cell_bijection(dotted ? Expr(:call, law.args[1], law.args[2].args...) : law)
    spec === nothing && return x
    written = dotted ? Expr(:., spec.law.args[1], Expr(:tuple, spec.law.args[2:end]...)) : spec.law
    _brm_is_simplex_bijection(spec.bijection) && return Expr(:call, x.args[1], lhs, written)
    Expr(:call, x.args[1], Expr(:(::), lhs, Expr(:call, spec.bijection, spec.total)), written)
end

# ---- A simplex per cell: `theta ~ Dirichlet(K, a)` ---------------------------
#
# In a `@plate` cell, `theta ~ Dirichlet(K, a)` or `theta ~ Dirichlet(alpha)` on
# a bare name declares a simplex latent of the cell (snag
# `mixed-membership-1a1930a6`, design decision `0b9jgl5`): one draw of the
# Dirichlet per cell, the rows of a per-unit membership matrix. It is sampled
# in the coordinates and through the map of `shares(total)` above with the
# total 1, `theta = softmax(sum_to_zero_constrain(y))` with `K - 1` coordinates
# `y` (the transform Stan's own `simplex[K]` uses), and its density is the
# Dirichlet's at `theta` plus the map's `sum(log.(theta))`. A bare name in a
# plate cell is never data (an observation reads `y[i]`), so the statement is
# rewritten here into the internal law keywords `_brm_bijection = :simplex,
# _brm_total = 1.0`; the backends, the descriptor, `brm_start` and the
# coordinate transport then read it as a latent through a bijection, one
# carrier `theta_coordinates` per cell on SBBRMI and one joint draw per cell on
# RKBRMI.
_brm_is_dirichlet_head(h) = h === :Dirichlet || h === Dirichlet ||
    (Meta.isexpr(h, :., 2) && h.args[2] == QuoteNode(:Dirichlet))
_brm_is_cell_dirichlet(x) = Meta.isexpr(x, :call, 3) && x.args[1] === :~ &&
    x.args[2] isa Symbol && Meta.isexpr(x.args[3], :call) &&
    _brm_is_dirichlet_head(x.args[3].args[1])

function _brm_desugar_cell_dirichlet(x)
    name, law = x.args[2], x.args[3]
    arguments = law.args[2:end]
    any(a -> Meta.isexpr(a, (:parameters, :kw)), arguments) && error(
        "@brm: cell latent `$name ~ $law`: `Dirichlet` takes positional arguments, " *
        "`Dirichlet(K, a)` (K entries, concentration a) or `Dirichlet(alpha)`")
    length(arguments) in (1, 2) || error(
        "@brm: cell latent `$name ~ $law`: `Dirichlet` takes `(K, a)` or `(alpha)`; " *
        "got $(length(arguments)) arguments")
    Expr(:call, :~, name, Expr(:call, law.args...,
        Expr(:kw, :_brm_bijection, QuoteNode(:simplex)), Expr(:kw, :_brm_total, 1.0)))
end

# ---- The stick frame: a cell simplex whose concentration is a model value -----
#
# When the Dirichlet's concentration reads something the model samples (a
# parameter, `theta ~ Dirichlet(K, a)` with `a ~ LogNormal(…)`; another simplex,
# `theta ~ Dirichlet(alpha .* beta)`; a value computed from one), the
# coordinates above fail twice (WarmupHMC snag `hierarchical-spa-1a7808bd`,
# user decision `1dga5jf`): a weight whose concentration is near 1e-3 falls
# below the smallest float, where the Dirichlet's density is `+Inf`, and a
# coordinate's scale is about one over its concentration, a funnel between the
# simplex and what sets the concentration. Such a latent is sampled in the
# stick-breaking frame instead: stick `k` is `V_k ~ Beta(a_k, b_k)` with
# `b_k = a_{k+1} + … + a_K`, written in the coordinate `s_k` through
#
#     logit(V_k) = log σ(s_k) / a_k − log σ(−s_k) / b_k,
#
# and `theta_k = V_k ∏_{j<k} (1 − V_j)`. The density of the coordinates, the
# Dirichlet with the map's Jacobian, is one term per stick computed from `s`
# in log space: it never forms the weights, and the two parts are never added
# apart (they cancel to rounding error below a concentration of about 1e-12).
# RKBRMI takes the map and the density from ReparametrizableDistributions'
# `dirichlet_log_simplex!`, SBBRMI from StanBlocks' `dirichlet_stick_*`
# functions; both are the same frame, so the two backends sample the same
# coordinates. The latent's values, starts and draws stay the simplex.
#
# The frame is a fact of the model, not of the statement: whether a name is a
# sampled value is known once the model is lowered. A backend marks its copy of
# the cell (`_brm_mark_stick_cell_latents`) with the bijection `:stick_simplex`
# in place of `:simplex`.
using ReparametrizableDistributions: dirichlet_log_simplex!

_brm_is_simplex_bijection(bijection) = bijection === :simplex || bijection === :stick_simplex

# The simplex latents of kernel `rhs`'s cell whose concentration reads a
# sampled value. `brmi` is the lowered model: its data-only assignments are
# data columns (`_brm_resolve_data_assignments`).
Base.@nospecializeinfer function _brm_stick_cell_latents(@nospecialize(brmi::BRMI), rhs)
    sticks = Set{Symbol}()
    parts = _sb_kernel_lambda_parts(first(getargs(rhs)))
    parts === nothing && return sticks
    params, body = parts
    arguments = getargs(rhs)[2:end]
    # A cell with mismatched formals is refused by the backend that lowers it.
    length(params) == length(arguments) || return sticks
    draws, assignments = Pair{Symbol,Any}[], Pair{Symbol,Any}[]
    _brm_cell_bindings!(draws, assignments, body)
    any(((_, law),) -> (spec = _brm_cell_bijection(law);
        spec !== nothing && spec.bijection === :simplex), draws) || return sticks
    # A formal is its argument; a name the cell draws is sampled, unless the
    # statement observes a formal (`y[i] ~ …` slices `y`).
    sampled = Dict{Symbol,Bool}(param => _brm_reads_sampled(argument)
        for (param, argument) in zip(params, arguments))
    for (name, _) in draws
        name in params || (sampled[name] = true)
    end
    reads(x) = any(_brm_cell_value_refs!(Set{Symbol}(), x)) do name
        haskey(sampled, name) ? sampled[name] :
            _brm_has_operation(brmi, name) && _brm_reads_sampled(_brm_operation(brmi, name))
    end
    # Cell locals, to a fixed point: a prior may be authored after its readers.
    changed = true
    while changed
        changed = false
        for (name, value) in assignments
            get(sampled, name, false) && continue
            reads(value) && (sampled[name] = changed = true)
        end
    end
    for (name, law) in draws
        spec = _brm_cell_bijection(law)
        spec !== nothing && spec.bijection === :simplex || continue
        any(reads, spec.law.args[2:end]) && push!(sticks, name)
    end
    sticks
end

# The cell's `name ~ law` and `name = value` statements, wherever they nest.
function _brm_cell_bindings!(draws, assignments, statements)
    for statement in statements
        x = Meta.isexpr(statement, :local, 1) ? only(statement.args) : statement
        x isa Expr || continue
        if Meta.isexpr(x, :call, 3) && x.args[1] in (:~, :.~)
            x.args[2] isa Symbol && push!(draws, x.args[2] => x.args[3])
        elseif Meta.isexpr(x, :(=), 2)
            name = Meta.isexpr(x.args[1], :ref) ? first(x.args[1].args) : x.args[1]
            name isa Symbol && push!(assignments, name => x.args[2])
        elseif !Meta.isexpr(x, :->)
            _brm_cell_bindings!(draws, assignments, x.args)
        end
    end
end

# The cell's statements with the `sticks` latents' bijection `:stick_simplex`.
function _brm_mark_stick_cell_latents(statements, sticks)
    isempty(sticks) && return statements
    stick(arg) = Meta.isexpr(arg, :kw, 2) && arg.args[1] === :_brm_bijection ?
        Expr(:kw, :_brm_bijection, QuoteNode(:stick_simplex)) : arg
    Any[Meta.isexpr(statement, :call, 3) && statement.args[1] === :~ &&
            statement.args[2] in sticks && Meta.isexpr(statement.args[3], :call) ?
            Expr(:call, :~, statement.args[2],
                Expr(:call, Any[stick(arg) for arg in statement.args[3].args]...)) : statement
        for statement in statements]
end

# Every kernel's stick latents, by the kernel's name.
Base.@nospecializeinfer function _brm_stick_cells(@nospecialize(brmi::BRMI))
    cells = Dict{Symbol,Set{Symbol}}()
    for (key, op_nc) in _brm_operation_entries(brmi)
        op = _named_op(op_nc)
        op isa ExprColumn && getf(op) === (~) || continue
        rhs = _as_expr_column(last(getargs(op, 2)))
        rhs !== nothing && getf(rhs) === kernel || continue
        sticks = _brm_stick_cell_latents(brmi, rhs)
        isempty(sticks) || (cells[key] = sticks)
    end
    cells
end

# The law a cell latent through `bijection` admits: `shares` a positive
# univariate family, `simplex` the Dirichlet.
_brm_check_cell_bijection_family(bijection::Symbol, family, lhs) =
    _brm_check_cell_bijection_family(Val(bijection), family, lhs)
_brm_check_cell_bijection_family(::Val{:shares}, family, lhs) =
    _brm_check_shares_family(family, lhs)
function _brm_check_cell_bijection_family(::Union{Val{:simplex},Val{:stick_simplex}}, family, lhs)
    family === Dirichlet || error(
        "@brm: internal: simplex cell latent `$lhs` has the law `$family`, not `Dirichlet`")
    nothing
end

# The authored spelling of a latent through `bijection`, for messages.
_brm_cell_bijection_shown(lhs, bijection) =
    _brm_is_simplex_bijection(bijection) ? "$lhs ~ Dirichlet(…)" : "$lhs::$bijection(…) ~ …"

# The bijection a law carries, its total and the law without them; `nothing`
# for a law without one.
function _brm_cell_bijection(law)
    Meta.isexpr(law, :call) || return nothing
    bijection = total = nothing
    rest = Any[]
    for arg in law.args[2:end]
        if Meta.isexpr(arg, :kw, 2) && arg.args[1] === :_brm_bijection
            bijection = arg.args[2] isa QuoteNode ? arg.args[2].value : arg.args[2]
        elseif Meta.isexpr(arg, :kw, 2) && arg.args[1] === :_brm_total
            total = arg.args[2]
        else
            push!(rest, arg)
        end
    end
    bijection === nothing && return nothing
    (; bijection, total, law=Expr(:call, law.args[1], rest...))
end

# `shares` takes a positive latent: its law is a continuous univariate family
# on `(0, Inf)`.
function _brm_check_shares_family(family, lhs)
    family isa Type && family <: UnivariateDistribution &&
        family <: ContinuousDistribution || error(
        "@brm: `$lhs::shares(…)` needs a continuous univariate Distributions " *
        "family such as `LogNormal(…)` or `Gamma(…)`; got `$family`")
    lo, hi = _brm_total_family_support(family, lhs)
    lo == 0 && hi == Inf || error(
        "@brm: `$lhs::shares(total)` declares a positive latent summing to " *
        "`total`; `$family` lives on [$lo, $hi]. A log-scale latent " *
        "`eta ~ Normal(location, scale)` is the same model as " *
        "`T ~ LogNormal(location, scale)` with `T = exp.(eta)`: write that one")
    nothing
end

# A family's support, read from an instance with unit arguments.
function _brm_total_family_support(family, lhs)
    d = nothing
    for n in 0:3
        d = try
            family(ntuple(_ -> 1.0, n)...)
        catch
            nothing
        end
        d === nothing || break
    end
    d === nothing && error(
        "@brm: cannot read the support of cell latent `$lhs`'s family `$family`")
    (minimum(d), maximum(d))
end

# The coordinate latent's name for a latent `name` (SBBRMI).
_brm_total_coordinates_name(name::Symbol) = Symbol(name, "_coordinates")
_brm_stick_concentration_name(name::Symbol) = Symbol(name, "_stick_concentration")

# ---- Julia maps (brm_start, the RK geometry, tests) ---------------------------

# Free coordinates of a sum-to-zero vector `z` (length K) in Stan's isometric
# basis, and back.
function _brm_sum_to_zero_free(z::AbstractVector)
    K = length(z)
    s = cumsum(z)
    [(s[j] - j * z[j+1]) / sqrt(j * (j + 1)) for j in 1:K-1]
end
@_brm_source function _brm_sum_to_zero_values(y::AbstractVector)
    j = 1:length(y)
    # A padded empty JAX row has index zero. Keep its unused division finite
    # so reverse mode cannot carry a NaN into another cell's coordinates.
    w = y ./ sqrt.(max.(j .* (j .+ 1), 1))
    backwards = length(y) + 1 .- j
    # Accumulate from the empty tail upwards, then read the tails in coordinate order.
    tails = cumsum(vcat(0.0, w[backwards]))
    tails[vcat(length(y) + 1, backwards)] .- vcat(0.0, j .* w)
end

# One cell's coordinates of positive values `T` (they depend on the shares
# only), the log values of coordinates `y` with total `total`, and the values.
function _brm_shares_coordinates(T::AbstractVector{<:Real})
    isempty(T) && return Float64[]
    eta = log.(T)
    _brm_sum_to_zero_free(eta .- sum(eta) / length(eta))
end
@_brm_source function _brm_shares_log_values(y::AbstractVector{<:Real}, total::Real)
    z = _brm_sum_to_zero_values(y)
    log(total) .- logsumexp(z) .+ z
end
@_brm_source _brm_shares_values(y::AbstractVector{<:Real}, total::Real) =
    exp.(_brm_shares_log_values(y, total))


# ---- SBBRMI: the cell statements ----------------------------------------------
#
# `name ~ Family(args…; _brm_bijection = :shares, _brm_total = total)`
# becomes, in StanBlocks spelling,
#
#     name_coordinates::vector[brm_shares_count(args…) - 1] ~ flat()
#     name_evidence ~ observation_submodel(; total, name_coordinates, family, args…)
#     name = brm_shares_values(name_coordinates, total)
#
# `nothing` for any other statement.
function _sb_cell_total_coordinates(x, scope)
    Meta.isexpr(x, :call, 3) && x.args[1] === :~ || return nothing
    spec = _brm_cell_bijection(x.args[3])
    spec === nothing && return nothing
    lhs = x.args[2]
    lhs isa Symbol || error(
        "@brm: internal: a `shares` latent `$lhs` is not a bare cell name")
    _brm_is_simplex_bijection(spec.bijection) &&
        return _sb_cell_simplex_coordinates(lhs, spec, scope)
    bounded = _brm_cell_lower_parts(spec.law, scope)
    bounded === nothing || return _sb_lower_cell_coordinates(lhs, spec, bounded, scope)
    _brm_check_shares_family(_sb_cell_binding(scope, first(spec.law.args)), lhs)
    call = _sb_cell_family(spec.law, scope)
    family = Meta.isexpr(call, :call) && first(call.args) isa Symbol ?
        _brm_stan_token(first(call.args)) : nothing
    family === nothing && error(
        "@brm: internal: cell latent `$lhs`'s law has no StanBlocks family token")
    # The total in the cell's StanBlocks spelling.
    total = _sb_cell_value(spec.total, scope)
    coordinates = _brm_total_coordinates_name(lhs)
    Any[_sb_shares_flat_coordinates(coordinates, call.args[2:end]),
        _sb_shares_total_evidence(lhs, total,
            Expr(:call, brm_shares_total, coordinates, family, call.args[2:end]...)),
        Expr(:(=), lhs, Expr(:call, brm_shares_values, coordinates, total))]
end

function _sb_shares_flat_coordinates(coordinates, arguments)
    count = Expr(:call, :-, Expr(:call, brm_shares_count, arguments...), 1)
    Expr(:call, :~, Expr(:(::), coordinates, Expr(:ref, :vector, count)), Expr(:call, :flat))
end

# `theta ~ Dirichlet(K, a)` (or `Dirichlet(alpha)`) in a cell becomes
#
#     theta_coordinates ~ brm_cell_dirichlet(rep_vector(a, K))
#     theta = brm_shares_values(theta_coordinates, 1.0)
#
# and, in the stick frame of a concentration the model samples,
#
#     theta_stick_concentration = rep_vector(a, K)
#     theta_coordinates ~ brm_cell_stick_dirichlet(theta_stick_concentration)
#     theta = brm_cell_stick_values(theta_coordinates, theta_stick_concentration)
function _sb_cell_simplex_coordinates(lhs, spec, scope)
    _brm_check_cell_bijection_family(spec.bijection, _sb_cell_binding(scope, first(spec.law.args)), lhs)
    arguments = Any[_sb_cell_value(a, scope) for a in spec.law.args[2:end]]
    alpha = length(arguments) == 2 ?
        Expr(:call, :rep_vector, arguments[2], arguments[1]) : only(arguments)
    coordinates = _brm_total_coordinates_name(lhs)
    if spec.bijection === :stick_simplex
        # Keep the actual concentration at the point, including any cell
        # computations. The start inverse reads it once for all the sticks.
        concentration = _brm_stick_concentration_name(lhs)
        return Any[Expr(:(=), concentration, alpha),
            Expr(:call, :~, coordinates, Expr(:call, brm_cell_stick_dirichlet, concentration)),
            Expr(:(=), lhs, Expr(:call, brm_cell_stick_values, coordinates, concentration))]
    end
    Any[Expr(:call, :~, coordinates, Expr(:call, brm_cell_dirichlet, alpha)),
        Expr(:(=), lhs, Expr(:call, brm_shares_values, coordinates, 1.0))]
end


# The cell latents a kernel body samples through a bijection, name =>
# bijection. Shared by the backends' checks, the descriptor and `brm_start`.
function _brm_cell_total_latents(body_stmts, scope; lower_bounded_only=false)
    found = Dict{Symbol,Symbol}()
    for x in body_stmts
        Meta.isexpr(x, :call, 3) && x.args[1] === :~ || continue
        spec = _brm_cell_bijection(x.args[3])
        spec === nothing && continue
        lhs = x.args[2]
        lhs isa Symbol || continue
        bounded = _brm_cell_lower_parts(spec.law, scope)
        lower_bounded_only && bounded === nothing && continue
        bounded === nothing ?
            _brm_check_cell_bijection_family(spec.bijection,
                _sb_cell_binding(scope, first(spec.law.args)), lhs) :
            _brm_lower_floor(_sb_cell_binding(scope, first(bounded.base.args)))
        found[lhs] = spec.bijection
    end
    found
end

# Such a latent is a cell latent: a bare name that is no sliced input of the
# cell and no `=` binding of it.
function _brm_check_cell_total_latents(body_stmts, params, scope; prefix="@brm")
    for (lhs, bijection) in _brm_cell_total_latents(body_stmts, scope)
        shown = _brm_cell_bijection_shown(lhs, bijection)
        lhs in params && error(
            "$prefix: `$shown` observes the cell's input `$lhs`; " *
            (_brm_is_simplex_bijection(bijection) ? "observe it as `$lhs[i] ~ …`, or name the latent " *
                "something the cell does not read as an input" :
                "a typed left-hand side declares a latent of the cell"))
        any(s -> Meta.isexpr(s, :(=)) && first(s.args) === lhs, body_stmts) && error(
            "$prefix: `$shown` needs a name no `=` in the cell binds")
    end
end

# The latents sampled through a bijection across a model's kernel cells,
# name => bijection; a simplex in the stick frame reads `:stick_simplex`.
function _brm_total_latent_kinds(brmi)
    found = Dict{Symbol,Symbol}()
    for (_, op_nc) in pairs(brmi.operations)
        op = _as_expr_column(parent(op_nc)); isnothing(op) && continue
        getf(op) === (~) || continue
        _, rhs_raw = getargs(op, 2)
        rhs = _as_expr_column(rhs_raw); isnothing(rhs) && continue
        getf(rhs) === kernel || continue
        args = getargs(rhs)
        isempty(args) && continue
        lam = _brm_inline_expr(first(args))
        (lam isa Expr && length(lam.args) >= 2) || continue
        body = lam.args[2]
        stmts = Meta.isexpr(body, :block) ? body.args : Any[body]
        merge!(found, _brm_cell_total_latents(stmts, _brm_inline_scope(first(args))))
    end
    any(==(:simplex), values(found)) || return found
    lowered, _ = _brm_resolve_data_assignments(brmi; prefix="BRM")
    for sticks in values(_brm_stick_cells(lowered)), name in sticks
        found[name] = :stick_simplex
    end
    found
end

# The first and last entry of each cell among a cell latent's flat values.
function _brm_total_cell_ranges(output, n)
    # Cells of one length are the columns of a `matrix[K, cells]`.
    ends = output.segments !== nothing ? output.segments :
        output.dims isa Tuple && length(output.dims) == 2 ?
            collect(output.dims[1]:output.dims[1]:prod(output.dims)) : [n]
    ([1; ends[1:end-1] .+ 1], ends)
end

# `brm_start` on SBBRMI gives such a latent its values, one vector per cell or
# one flat vector; the start writes the coordinates of their shares, and
# `brm_start` then checks that the model's values are the given ones (the
# given values must sum to each cell's total).
function _brm_total_start_target(t, bijection, d)
    coordinates = _brm_total_coordinates_name(t.name)
    isempty(brm_outputs(d; logical=coordinates)) && error(
        "brm_start: cell latent `$(_brm_cell_bijection_shown(t.name, bijection))` has no sampled coordinates " *
        "`$coordinates` in this model")
    values = _brm_start_flat_values(t.name, brm_output(d, t.name), t.value)
    any(<=(0), values) && error(
        "brm_start: cell latent `$(_brm_cell_bijection_shown(t.name, bijection))` is positive; its start needs positive values")
    starts, ends = _brm_total_cell_ranges(brm_output(d, t.name), length(values))
    coords = reduce(vcat, (_brm_shares_coordinates(values[a:b])
        for (a, b) in zip(starts, ends)); init=Float64[])
    all(isfinite, coords) || error(
        "brm_start: cell latent `$(_brm_cell_bijection_shown(t.name, bijection))`'s values have no finite coordinates")
    merge(t, (; name=coordinates, value=coords))
end

# ---- RKBRMI: the law of one cell's latent --------------------------------------
#
# RKBRMI declares `name[i] ~ _BRMShares{Family}(n, total, args…)` in the cell:
# RKPPL's joint latent per index (rkppl-use §13, "One joint latent per index").
# `n` is the latent's length, `length` of the first law argument that reads
# only data. The family is a type parameter, as RKPPL needs for an inferable
# density; the ReactiveKernels extension gives the law its geometry and density.
struct _BRMShares{F,A<:Tuple}
    args::A
end
(::Type{_BRMShares{F}})(n::Integer, total::Real, args...) where {F} =
    _BRMShares{F,typeof(args)}(args)

# A simplex per cell, `theta ~ Dirichlet(K, a)` or `Dirichlet(alpha)`: RKBRMI
# declares `name[i] ~ _BRMCellDirichlet(K, 1.0, args…)`, the joint latent of
# `shares` with the total 1 (`K` the latent's length, `args` the authored law's
# arguments); the ReactiveKernels extension gives it the same geometry and the
# Dirichlet density.
struct _BRMCellDirichlet{A<:Tuple}
    args::A
end
_BRMCellDirichlet(n::Real, total::Real, args...) = _BRMCellDirichlet{typeof(args)}(args)

# The Dirichlet's log density at the simplex `w`, with the concentration of
# `Dirichlet(K, a)` (every entry `a`; `K` is the simplex's length) or of
# `Dirichlet(alpha)`.
@_brm_source function _brm_cell_dirichlet_logpdf(w, K::Real, a::Real)
    n = length(w)
    n == K || _brm_cell_dirichlet_length_error(K, n)
    SpecialFunctions.loggamma(n * a) - n * SpecialFunctions.loggamma(a) + (a - 1) * sum(log.(w))
end
@_brm_source function _brm_cell_dirichlet_logpdf(w, alpha::AbstractVector)
    length(alpha) == length(w) || _brm_cell_dirichlet_length_error(length(alpha), length(w))
    SpecialFunctions.loggamma(sum(alpha)) +
        sum((alpha .- 1) .* log.(w) .- SpecialFunctions.loggamma.(alpha))
end
@noinline _brm_cell_dirichlet_length_error(K, n) = throw(DimensionMismatch(
    "a `Dirichlet` cell latent has $n entries in this cell; its concentration has $K"))
# Its ReactiveKernels translation (`@_brm_translation`): the same error with a
# fixed message, since `cpp_source` formats no strings.
@_brm_translation _brm_cell_dirichlet_length_error(K, n) = throw(DimensionMismatch(
    "a `Dirichlet` cell latent's length differs from its concentration's"))

# The same latent in the stick frame, for a concentration the model samples:
# RKBRMI declares `name[i] ~ _BRMCellStickDirichlet(K, 1.0, args…)`. Its
# geometry is ReparametrizableDistributions' `dirichlet_log_simplex!` (the
# ReactiveKernels extension), which gives the simplex and the density of the
# `K - 1` coordinates together.
struct _BRMCellStickDirichlet{A<:Tuple}
    args::A
end
_BRMCellStickDirichlet(n::Real, total::Real, args...) = _BRMCellStickDirichlet{typeof(args)}(args)

# The concentration as `dirichlet_log_simplex!` reads it: the one number of
# `Dirichlet(K, a)`, or the vector of `Dirichlet(alpha)`; `n` is the simplex's
# length.
@_brm_source function _brm_stick_concentration(n::Integer, K::Real, a::Real)
    n == K || _brm_cell_dirichlet_length_error(K, n)
    a
end
@_brm_source function _brm_stick_concentration(n::Integer, alpha::AbstractVector)
    length(alpha) == n || _brm_cell_dirichlet_length_error(length(alpha), n)
    alpha
end

# `log.(theta)` of one cell's coordinates `s` and the density of `s`: the
# Dirichlet's at `theta` with the map's Jacobian, as one term per stick.
@inline function _brm_stick_frame(s::AbstractVector, n::Integer, alpha)
    log_values = Vector{float(promote_type(eltype(s), eltype(alpha)))}(undef, n)
    density, _ = dirichlet_log_simplex!(log_values, s; alpha)
    log_values, density
end
# The emitted sampler's coordinates and learned concentration share a
# floating-point type. Give the emitter its buffer in that type, leaving
# mixed-precision promotion to native Julia. Both call the same RD primitive.
@_brm_translation function _brm_stick_frame(s::AbstractVector, n::Integer, alpha)
    log_values = similar(s, n)
    density, pos = dirichlet_log_simplex!(log_values, s; alpha=alpha)
    (log_values, density)
end
@_brm_source _brm_stick_log_values(s::AbstractVector, n::Real, K::Real, a::Real) =
    first(_brm_stick_frame(s, Int(n), _brm_stick_concentration(Int(n), K, a)))
@_brm_source _brm_stick_log_values(s::AbstractVector, n::Real, alpha::AbstractVector) =
    first(_brm_stick_frame(s, Int(n), _brm_stick_concentration(Int(n), alpha)))
@_brm_source _brm_stick_values(s::AbstractVector, n::Real, K::Real, a::Real) =
    exp.(_brm_stick_log_values(s, n, K, a))
@_brm_source _brm_stick_values(s::AbstractVector, n::Real, alpha::AbstractVector) =
    exp.(_brm_stick_log_values(s, n, alpha))
@_brm_source _brm_stick_logdensity(s::AbstractVector, n::Real, K::Real, a::Real) =
    last(_brm_stick_frame(s, Int(n), _brm_stick_concentration(Int(n), K, a)))
@_brm_source _brm_stick_logdensity(s::AbstractVector, n::Real, alpha::AbstractVector) =
    last(_brm_stick_frame(s, Int(n), _brm_stick_concentration(Int(n), alpha)))

# The coordinates of the simplex `w` (brm_start, the RK geometry's inverse).
# Stick `k` holds `w[k]` of what the sticks before it left, and its coordinate
# solves the frame's equation for that fraction.
_brm_stick_coordinates(w::AbstractVector{<:Real}, n::Real, K::Real, a::Real) =
    _brm_stick_coordinates(w, fill(float(_brm_stick_concentration(Int(n), K, a)), Int(n)))
_brm_stick_coordinates(w::AbstractVector{<:Real}, n::Real, alpha::AbstractVector) =
    _brm_stick_coordinates(w, _brm_stick_concentration(Int(n), alpha))
function _brm_stick_coordinates(w::AbstractVector{<:Real}, alpha::AbstractVector{<:Real})
    K = length(w)
    length(alpha) == K || _brm_cell_dirichlet_length_error(length(alpha), K)
    s = Vector{Float64}(undef, max(K - 1, 0))
    # What sticks `k + 1, …, K` hold of the weights and of the concentration,
    # summed from the tail.
    rest, b = Float64(w[K]), Float64(alpha[K])
    for k in (K - 1):-1:1
        s[k] = _brm_stick_coordinate(log(w[k]) - log(rest), Float64(alpha[k]), b)
        rest += w[k]
        b += alpha[k]
    end
    s
end

# The `s` with `log σ(s) / a − log σ(−s) / b == t`. The left side increases in
# `s` with a curvature of one sign, so Newton's iteration converges from any
# start.
function _brm_stick_coordinate(t::Real, a::Real, b::Real)
    s = 0.0
    for _ in 1:100
        step = (loglogistic(s) / a - loglogistic(-s) / b - t) /
            (logistic(-s) / a + logistic(s) / b)
        s -= step
        abs(step) <= 1e-14 * (1 + abs(s)) && break
    end
    s
end

# The law's arguments at entry `k` (a number is every entry's), and the check
# that its array arguments have the latent's length.
@inline _brm_shares_entries(args::Tuple, k) =
    map(arg -> arg isa AbstractArray ? arg[k] : arg, args)
@inline function _brm_shares_check_lengths(args::Tuple, T)
    foreach(args) do arg
        arg isa AbstractArray && length(arg) != length(T) &&
            _brm_shares_length_error(length(arg), length(T))
    end
    nothing
end
@noinline _brm_shares_length_error(m, n) = throw(DimensionMismatch(
    "a `shares(total)` cell latent has $n entries in this cell; its law has an " *
    "argument of length $m"))
# Its ReactiveKernels translation: the same error with a fixed message, since
# `cpp_source` formats no strings.
@_brm_translation _brm_shares_length_error(m, n) = throw(DimensionMismatch(
    "a `shares(total)` cell latent's law has an argument whose length differs " *
    "from the latent's"))

# Density graphs validate only extents here; active law arguments remain
# visible as elementwise reads in the graph's plate. The law arguments' extents
# come as one tuple, so the method has a recorded source that `cpp_source`
# translates: a provided source takes a fixed number of arguments. The range is
# `1:n`; ReactiveKernels' C++ does not translate `Base.OneTo(n)` yet (snag
# ReactiveKernels `cpp-source-base-ff66877a`).
@_brm_source function _brm_density_indices(n::Integer, lengths::Tuple)
    for m in lengths
        m == n || _brm_shares_length_error(m, n)
    end
    1:n
end

# ---- A completion with group totals: `mi(x)::shares(total, rows) ~ Law(…)` ---
#
# At model scope, with a binding `rows = groups(g => labels)` (or the call
# written in place), `mi(x)::shares(total, rows) ~ Law(args…)` says that the
# completed `x[rows[k]]` sums to `total[k]` for every entry `k` of `labels`
# (snag `mi-completion-wi-54222432`, design decision `0guq37f`). Per group, the
# missing entries are the group's residual, `total[k]` minus its observed
# entries, times shares: the cell latent's bijection above, with the law's
# density at the values plus `sum(log.(x[missing])) - log(residual)`. A group
# with one missing entry sets it to the residual (no coordinate; the law's
# density there still counts). Missing entries of no group stay free.
#
# The typed left-hand side is rewritten, before parsing, into internal `mi`
# keywords naming the three data columns,
# `mi(x; _brm_shares_group = g, _brm_shares_cells = labels, _brm_shares_total = total)`,
# which `_brm_missing_response_plan` turns into `_BRMMissingTotals`.
const _BRM_MI_TOTAL_KEYS = (:_brm_shares_group, :_brm_shares_cells, :_brm_shares_total)

# `mi(x)::shares(total, rows) .~ Law.(args…)`, the 0.3.0 spelling of a law per
# entry, becomes `mi(x; …) .~ Law.(args…)` the same way.
function _brm_desugar_mi_totals(x, groupings, grouped_reads)
    Meta.isexpr(x, :block) && return Expr(:block,
        map(s -> _brm_desugar_mi_totals(s, groupings, grouped_reads), x.args)...)
    Meta.isexpr(x, :call, 3) && x.args[1] in (:~, :.~) && Meta.isexpr(x.args[2], :(::), 2) &&
        isxcall(x.args[2].args[1], :mi) || return x
    shown = sprint(Base.show_unquoted, x.args[2])
    completion, type = x.args[2].args
    length(completion.args) == 2 && completion.args[2] isa Symbol || error(
        "@brm: `$shown`: a completion with group totals names one data column, " *
        "`mi(x)::shares(total, rows)`")
    bijection = Meta.isexpr(type, :call) ? first(type.args) : type
    bijection === :shares || error(
        "@brm: `$shown` names no bijection of a completion; the typed left-hand side " *
        "is `mi(x)::shares(total, rows)`: the completed `x[rows[k]]` sums to `total[k]`")
    Meta.isexpr(type, :call, 3) && type.args[2] isa Symbol || error(
        "@brm: `$shown`: `mi(x)::shares(total, rows)` takes the data vector of the " *
        "groups' totals and their rows, a binding `rows = groups(g => labels)`")
    total, rows = type.args[2], type.args[3]
    binding = if rows isa Symbol
        haskey(groupings, rows) || error(
            "@brm: `$shown`: `$rows` is no model-scope binding `$rows = groups(g => labels)`")
        push!(grouped_reads, rows)
        groupings[rows]
    else
        call = isxcall(rows, :groups) ? _brm_plate_binding(rows) : nothing
        call === nothing && error(
            "@brm: `$shown`: the rows of `mi(x)::shares(total, rows)` are a binding " *
            "`rows = groups(g => labels)` or that call with data names `g` and `labels`")
        call
    end
    Expr(:call, x.args[1], Expr(:call, :mi, Expr(:parameters,
            Expr(:kw, :_brm_shares_group, binding.group),
            Expr(:kw, :_brm_shares_cells, binding.cells),
            Expr(:kw, :_brm_shares_total, total)), completion.args[2]),
        x.args[3])
end

# A completion with group totals prints as written,
# `mi(x)::shares(total, groups(g => labels))`, in listings and messages.
Base.show(io::IO, x::ExprColumn{typeof(mi)}) = begin
    kwargs = getkwargs(x)
    all(k -> haskey(kwargs, k), _BRM_MI_TOTAL_KEYS) && length(getargs(x)) == 1 ||
        return _brm_show_call(io, x)
    print(io, "mi(")
    _brm_show_operand(io, only(getargs(x)), 0)
    print(io, ")::shares(")
    _brm_show_operand(io, kwargs[:_brm_shares_total], 0)
    print(io, ", groups(")
    _brm_show_operand(io, kwargs[:_brm_shares_group], 0)
    print(io, " => ")
    _brm_show_operand(io, kwargs[:_brm_shares_cells], 0)
    print(io, "))")
end

# The completion statement `mi(x; _brm_shares_… = …)`: its inner column and the
# data names its keywords read, or `nothing` for any other left-hand side.
function _brm_mi_totals_lhs(lhs)
    isxcall(lhs, :mi) && length(lhs.args) == 3 && Meta.isexpr(lhs.args[2], :parameters) ||
        return nothing
    keywords = Dict(kw.args[1] => kw.args[2] for kw in lhs.args[2].args)
    Set(keys(keywords)) == Set(_BRM_MI_TOTAL_KEYS) || return nothing
    (; inner=lhs.args[3], reads=[keywords[k] for k in _BRM_MI_TOTAL_KEYS])
end

# The three data columns of a completion's group totals, or `nothing`.
function _brm_mi_totals_spec(lhs::ExprColumn; prefix)
    kwargs = getkwargs(lhs)
    present = filter(in(keys(kwargs)), _BRM_MI_TOTAL_KEYS)
    isempty(present) && return nothing
    length(present) == length(_BRM_MI_TOTAL_KEYS) || error(
        "$prefix: internal: a completion with group totals carries $present only")
    columns = map(k -> _brm_mi_totals_column(kwargs[k], lhs; prefix), _BRM_MI_TOTAL_KEYS)
    (; group=columns[1], cells=columns[2], total=columns[3])
end
function _brm_mi_totals_column(column, lhs; prefix)
    column isa NamedColumn && parent(column) isa DataColumn || error(
        "$prefix: `mi($(name(only(getargs(lhs)))))::shares(total, rows)` reads data " *
        "columns for the totals and the grouping; got $(column isa NamedColumn ? "`$(name(column))`, which is no data column" : typeof(column))")
    (; name=name(column), values=parent(parent(column)))
end

"""
    _BRMMissingTotals

The group totals of a completion `mi(x)::shares(total, rows)`: the three data
columns (`group`, `cells`, `total`), the number of free missing entries (first
in the plan's `missing_indices`), the inclusive ends of each constrained group
among the entries after them, and each group's residual.
"""
struct _BRMMissingTotals
    group::Symbol
    cells::Symbol
    total::Symbol
    nfree::Int
    ends::Vector{Int}
    residuals::Vector{Float64}
end

# The plan's missing indices, free first and then group by group, and the
# totals. The declared law checks each missing group's residual budget;
# a group without missing entries must already sum to its total.
function _brm_missing_totals(source, raw, missing_indices, spec; prefix)
    group, cells, total = spec.group, spec.cells, spec.total
    shown = "`mi($source)::shares($(total.name), groups($(group.name) => $(cells.name)))`"
    length(group.values) == length(raw) || error(
        "$prefix: $shown: `$(group.name)` has $(length(group.values)) entries for the " *
        "$(length(raw)) of `$source`")
    length(total.values) == length(cells.values) || error(
        "$prefix: $shown: `$(total.name)` has $(length(total.values)) totals for the " *
        "$(length(cells.values)) groups of `$(cells.name)`")
    all(t -> t isa Real && isfinite(t), total.values) || error(
        "$prefix: $shown: `$(total.name)` must hold finite numbers")
    rows = groups(group.values => cells.values)
    missing = falses(length(raw))
    missing[missing_indices] .= true
    grouped, ends, residuals = Int[], Int[], Float64[]
    ingroup = falses(length(raw))
    for (k, r) in enumerate(rows)
        ingroup[r] .= true
        observed = sum((Float64(raw[i]) for i in r if !missing[i]); init=0.0)
        residual = Float64(total.values[k]) - observed
        entries = filter(i -> missing[i], r)
        label = repr(cells.values[k])
        if isempty(entries)
            isapprox(observed, total.values[k]; rtol=1e-8, atol=1e-8) || error(
                "$prefix: $shown: group $label has no missing entry, and its entries sum " *
                "to $observed, not to its total $(total.values[k])")
            continue
        end
        # Feasibility depends on the declared law's lower support. The
        # completion lowering checks it after resolving that law.
        append!(grouped, entries)
        push!(ends, length(grouped))
        push!(residuals, residual)
    end
    free = filter(i -> !ingroup[i], missing_indices)
    (vcat(free, grouped), _BRMMissingTotals(group.name, cells.name, total.name,
        length(free), ends, residuals))
end

# Whether a completion's totals constrain any missing entry.
_brm_mi_grouped(::Nothing) = false
_brm_mi_grouped(t::_BRMMissingTotals) = !isempty(t.ends)

# The layout of a completion's missing entries from the column's values and
# presence mask (`_rk_presence_columns`) and the three group vectors, as
# RKBRMI's data preparations compute it in the graph
# (`brm_covariate_total_*`, statistical_models.jl): free and grouped row
# indices, all of them in the plan's order, the groups' ends and residuals.
# A non-centered completion also reads the axis of the grouped entries'
# coordinates and one placeholder per group, which its groups' weights
# observe (`_rk_emit_missing_totals!`).
function _brm_totals_layout(values, present, group, cells, totals)
    spec = (; group=(; name=:group, values=group), cells=(; name=:cells, values=cells),
        total=(; name=:total, values=totals))
    ordered, t = _brm_missing_totals(:x, values, findall(!, present), spec;
        prefix="RK backend")
    grouped = ordered[t.nfree+1:end]
    (; ordered, free=ordered[1:t.nfree], grouped, ends=t.ends, residuals=t.residuals,
        coordinates=collect(1:(length(grouped) - length(t.ends))),
        weights=zeros(length(t.ends)))
end
# RK's emitters need literal error messages and a lookup that works for
# both numbers and strings. Search sorted labels, but lay out the missing
# rows in the declared order of the cells and in row order within each cell.
@_brm_translation function _brm_totals_layout(values, present, group, cells, totals)
    n = length(values)
    m = length(cells)
    length(group) == n || throw(DimensionMismatch("the group column needs one entry per row"))
    length(totals) == m || throw(DimensionMismatch("each listed group needs one total"))
    labels = sort(cells)
    positions = zeros(Int, m)
    for k in 1:m
        j = searchsortedfirst(labels, cells[k])
        positions[j] == 0 || throw(ArgumentError("a group is listed twice"))
        positions[j] = k
    end

    observed = zeros(m)
    owner = zeros(Int, n)
    counts = zeros(Int, m)
    free = Int[]
    for r in 1:n
        j = searchsortedfirst(labels, group[r])
        if j <= m && isequal(labels[j], group[r])
            k = positions[j]
            if present[r]
                observed[k] += Float64(values[r])
            else
                owner[r] = k
                counts[k] += 1
            end
        elseif !present[r]
            push!(free, r)
        end
    end

    # Turn counts into offsets. Only groups with missing rows need a budget.
    ends = Int[]
    residuals = Float64[]
    offset = 0
    for k in 1:m
        total = Float64(totals[k])
        isfinite(total) || throw(ArgumentError("a group total must be finite"))
        count = counts[k]
        counts[k] = offset
        if count > 0
            offset += count
            push!(ends, offset)
            push!(residuals, total - observed[k])
        else
            tolerance = max(1e-8, 1e-8 * max(abs(observed[k]), abs(total)))
            isfinite(observed[k]) && abs(observed[k] - total) <= tolerance ||
                throw(ArgumentError("a complete group does not sum to its total"))
        end
    end
    grouped = zeros(Int, offset)
    for r in 1:n
        k = owner[r]
        if k != 0
            counts[k] += 1
            grouped[counts[k]] = r
        end
    end
    (; ordered=vcat(free, grouped), free, grouped, ends, residuals,
        coordinates=collect(1:(length(grouped) - length(ends))), weights=zeros(length(ends)))
end

# The values of the grouped entries from their coordinates (`K - 1` per group
# of `K`), and back (brm_start, the RK geometry, tests).
@_brm_source function _brm_grouped_shares_values(y::AbstractVector{<:Real}, ends, residuals)
    out = similar(y, ends[end])
    start, coordinate = 1, 1
    for (k, stop) in enumerate(ends)
        K = stop - start + 1
        out[start:stop] = _brm_shares_values(view(y, coordinate:coordinate+K-2), residuals[k])
        start, coordinate = stop + 1, coordinate + K - 1
    end
    out
end
function _brm_grouped_shares_coordinates(x::AbstractVector{<:Real}, ends)
    start = 1
    coordinates = Float64[]
    for stop in ends
        append!(coordinates, _brm_shares_coordinates(x[start:stop]))
        start = stop + 1
    end
    coordinates
end


# The data keys of a completion's group totals.
_sb_mi_totals_keys(source::Symbol) = (; free=Symbol(:Jfree_, source), grouped=Symbol(:Jgrp_, source),
    ends=Symbol(source, :_shares_ends), residuals=Symbol(source, :_shares_residuals))

# Binds the group totals' data and returns the submodel's extra keywords.
function _sb_bind_mi_totals!(data, source, plan)
    totals = plan.totals
    keys = _sb_mi_totals_keys(source)
    data[keys.free] = plan.missing_indices[1:totals.nfree]
    data[keys.grouped] = plan.missing_indices[totals.nfree+1:end]
    data[keys.ends] = totals.ends
    data[keys.residuals] = totals.residuals
    keys
end

# ---- RKBRMI: the law of the grouped entries ------------------------------------
#
# RKBRMI declares the grouped entries as one joint latent of the completion,
# `y_shares[axes(rows, 1)] ~ _BRMGroupedShares{Family}(ends, residuals, args…)`
# (rk_missing_values.jl): its packed coordinates are SBBRMI's `y_shares`, the
# geometry maps them onto the entries (the ReactiveKernels extension), and the
# density is the law at the entries. The family is a type parameter, as RKPPL
# needs for an inferable density. RKPPL keeps a latent's density whether or
# not anything reads it, so the residuals inform the law either way.
struct _BRMGroupedShares{F,A<:Tuple}
    args::A
end
(::Type{_BRMGroupedShares{F}})(ends, residuals, args...) where {F} =
    _BRMGroupedShares{F,typeof(args)}(args)

# Non-centered (`RKBRMI(brmi; completions = :noncentered)`), the grouped
# entries' coordinates `z` are standard normal draws, `x` their values
# (`_brm_grouped_shares_values`), and each group observes the rest of the
# joint latent's density: the law at its entries, the shares' log-Jacobian
# `sum(log.(x)) - log(residual)`, less its coordinates' standard normal
# density. The coordinates then have exactly the centred joint latent's
# density, and every group's term belongs to the rows it completes, which the
# NLME paths read as unit draws (`brm_nlme_view`). A group with one entry has
# no coordinate; its term is the law at its residual.
#
# RKBRMI evaluates both per entry and per group (`brm_grouped_shares_local`,
# `brm_grouped_share_weights`, statistical_models.jl), so a cell reading one
# entry reads its group's coordinates only: an entry's value reads its group's
# coordinates and total, a group's term its entries, their law's arguments and
# its coordinates (snag saem-s-nuts-warm-28e5f1d9; before BRM 0.2.77 both were
# whole-vector functions, which every cell computed whole).
_brm_share_value(y::AbstractVector, slot::Integer, total::Real) =
    exp(_brm_shares_log_values(y, total)[slot])

# One group's term: `z` its coordinates, `x` its entries, `args` the law's
# arguments at its entries (or numbers). `Vararg{Any,N}` specializes on the
# law's arguments: an unspecialized varargs tuple holding an active vector
# needs Enzyme's runtime activity in the NLME paths' forward-over-reverse η
# Hessians. `A` is the law's arity (`-1` when the caller does not state it),
# so a graph adapter (`ext/rk_distribution_graphs.jl`) can state the
# signature; the per-group plate (`_rk_grouped_share_weights_template`) calls
# the bound instance as a constant callee.
struct _BRMGroupShareWeight{F,A} end
_BRMGroupShareWeight{F}() where {F} = _BRMGroupShareWeight{F,-1}()
function (::_BRMGroupShareWeight{F})(z, x, total, args::Vararg{Any,N}) where {F,N}
    _brm_shares_check_lengths(args, x)
    weight = -log(total)
    for j in eachindex(x)
        weight += logpdf(F(_brm_shares_entries(args, j)...), x[j]) + log(x[j])
    end
    for c in eachindex(z)
        weight += z[c]^2 / 2 + log(2π) / 2
    end
    weight
end

# The per-entry and per-group indices of grouped entries whose groups end at
# `ends` (inclusive, among the entries), the `K - 1` coordinates of a group of
# `K` following each other group after group: each entry's group coordinates,
# its slot in its group and its group's total; each group's entries and
# coordinates; a one per entry, which broadcasts the law's arguments onto the
# entries; and the entries' and groups' indices, the plates' domains.
#
# Comprehensions rather than `push!`: RK's emitters lengthen vectors of numbers
# only.
@_brm_source function _brm_grouped_shares_layout(ends, residuals)
    n = length(ends)
    first_entry = [k == 1 ? 1 : ends[k - 1] + 1 for k in 1:n]
    entry_group = Int[]
    for k in 1:n
        for entry in first_entry[k]:ends[k]
            push!(entry_group, k)
        end
    end
    entries = length(entry_group)
    group_entries = [collect(first_entry[k]:ends[k]) for k in 1:n]
    # The groups before group `k` have one coordinate fewer than entries each.
    group_coords = [collect((first_entry[k] - k + 1):(ends[k] - k)) for k in 1:n]
    entry_coords = [group_coords[entry_group[e]] for e in 1:entries]
    entry_slot = [e - first_entry[entry_group[e]] + 1 for e in 1:entries]
    entry_total = [Float64(residuals[entry_group[e]]) for e in 1:entries]
    (; entry_coords, entry_slot, entry_total, entry_ones=ones(entries), group_entries,
        group_coords, entry_ids=collect(1:entries), group_ids=collect(1:n), entry_group)
end

# One group's observed term: its density is the weight, whatever the placeholder
# it observes (the ReactiveKernels extension).
struct _BRMLogWeight{T<:Real}
    weight::T
end
