# ---- `HiddenMarkov(...)` in a cell on StanBlocks -------------------------------
#
# `y ~ HiddenMarkov(initial, transition, emissions)` in a `@plate` cell
# observes the cell's sequence `y` through BRM's forward-algorithm family:
#
#     y ~ brm_hidden_markov(log_initial, log_transition, emit, emit_rng)
#
# `emit(y_t, k, t)` is state k's emission log density at step t and
# `emit_rng(k, t)` draws from it; both are closures the cell builds from the
# authored emission argument (`_BRMHMMEmission`, hidden_markov.jl), so
# StanBlocks inlines each state's law into the generated function. Weights
# enter on the log scale: a probability `initial`/`transition` is passed as
# its `log`, a `log_weights = true` one as written. `initial` is the first
# step's state law, as in Stan's `hmm_marginal`, HiddenMarkovModels.jl and RK's
# `hmm_logdensity` (StanBlocks' `hmm_forward` instead moves its `rho` once
# before the first emission). The pointwise value is the sequence's log
# density, one per cell, as on RKBRMI.
#
# Discrete emissions observe an integer sequence (`_lpmf`), continuous ones a
# real sequence (`_lpdf`); Stan needs the suffix that matches the variate.


# Entry (k, t) of a broadcast emission argument, with the broadcast fused:
# a dotted call or operator is applied to its arguments' entries, the
# transpose of a vector is read along the step axis, and any other value is
# read by `brm_hmm_at`. `mu .+ beta .* transpose(x)` is `mu[k] + beta * x[t]`,
# so no states × steps matrix is formed (Stan does not broadcast a vector
# against a row vector).
_sb_hmm_dotted_operator(head) = head isa Symbol && (name = string(head);
    length(name) > 1 && startswith(name, ".") && Base.isoperator(Symbol(name[2:end])))
function _sb_hmm_entry(x, k, t, scope)
    x isa Real && return x
    if Meta.isexpr(x, :call) && _sb_hmm_dotted_operator(first(x.args))
        operator = Symbol(string(first(x.args))[2:end])
        return Expr(:call, operator, (_sb_hmm_entry(a, k, t, scope) for a in x.args[2:end])...)
    elseif _brm_is_broadcast_call(x)
        head = first(x.args)
        args = map(a -> _sb_hmm_entry(a, k, t, scope), x.args[2].args)
        name, operands = _sb_julia_stan_builtin(_sb_cell_binding(scope, head), args)
        return Expr(:call, something(name, head), operands...)
    elseif (Meta.isexpr(x, :call, 2) && x.args[1] in (:transpose, :permutedims)) ||
            Meta.isexpr(x, Symbol("'"), 1)
        inner = last(x.args)
        return _sb_hmm_entry(inner, t, k, scope)
    end
    Expr(:call, brm_hmm_at, x, k, t)
end
_sb_hmm_fused(x) = x isa Expr && (_brm_is_broadcast_call(x) ||
    Meta.isexpr(x, :call) && _sb_hmm_dotted_operator(first(x.args)))

# The Stan spelling of state k's (step t's) emission law: its StanBlocks
# family name and arguments, each read per state by its mode.
function _sb_hmm_state_law(emission::_BRMHMMEmission, state, k, t, captures)
    F = emission.families[state]
    arguments = Any[]
    for (capture, mode) in zip(captures[state], emission.modes[state])
        push!(arguments,
            mode === :row ? Expr(Symbol("'"), Expr(:ref, capture, k, :(:))) :
            mode === :col ? Expr(:ref, capture, :(:), k) :
            mode === :each ? _sb_hmm_entry(capture, k, t, nothing) : capture)
    end
    call = _sb_stan_distribution_call(F, Tuple(arguments), NamedTuple())
    discrete = F <: Distributions.DiscreteUnivariateDistribution
    (; name=first(call.args), arguments=call.args[2:end], discrete)
end

# Each state's law in turn: `law(state)` for state 1, else a branch on `k`.
function _sb_hmm_by_state(emission::_BRMHMMEmission, k, law)
    emission.broadcast && return law(1)
    K = length(emission.families)
    branch = law(K)
    for state in (K - 1):-1:1
        branch = Expr(:if, Expr(:call, :(==), k, state), law(state), branch)
    end
    branch
end

# `y ~ HiddenMarkov(...)` as cell statements: one local per non-name
# emission argument (computed once per cell, not once per state and step),
# then the observation through BRM's forward-algorithm family.
function _sb_cell_hidden_markov(x::Expr, scope)
    response, law = x.args[2], x.args[3]
    spec = _brm_hmm_call(law, head -> _sb_cell_family_binding(scope, head); context="sbimpl")
    emission = spec.emission
    statements = Any[]
    captures = map(enumerate(emission.arguments)) do (state, arguments)
        map(enumerate(arguments)) do (j, argument)
            # A broadcast read per state and step is fused into the law
            # (`_sb_hmm_entry`); its leaves are hoisted like any argument.
            emission.modes[state][j] === :each && _sb_hmm_fused(argument) &&
                return _sb_hmm_hoist_leaves!(statements, argument, scope, state, j)
            value = _sb_cell_value(argument, scope)
            value isa Union{Symbol,Real} && return value
            name = Symbol(:brm_hmm_emission_, state, :_, j)
            push!(statements, Expr(:(=), name, value))
            name
        end
    end
    y, k, t = :brm_hmm_y, :brm_hmm_k, :brm_hmm_t
    discrete = _brm_hmm_discrete(emission)
    density = _sb_hmm_by_state(emission, k, state -> begin
        law = _sb_hmm_state_law(emission, state, k, t, captures)
        Expr(:call, Symbol(law.name, law.discrete ? :_lpmf : :_lpdf), y, law.arguments...)
    end)
    draw = _sb_hmm_by_state(emission, k, state -> begin
        law = _sb_hmm_state_law(emission, state, k, t, captures)
        Expr(:call, Symbol(law.name, :_rng), law.arguments...)
    end)
    initial = _sb_cell_value(spec.initial, scope)
    transition = _sb_cell_value(spec.transition, scope)
    spec.log_weights || (initial = Expr(:call, :log, initial);
        transition = Expr(:call, :log, transition))
    family = discrete ? brm_hidden_markov_discrete : brm_hidden_markov
    push!(statements, Expr(:call, :~, response, Expr(:call, family, initial, transition,
        Expr(:->, Expr(:tuple, y, k, t), density), Expr(:->, Expr(:tuple, k, t), draw))))
    statements
end

# A fused broadcast with every non-name leaf bound to a cell local, its
# Julia callables spelled for Stan.
function _sb_hmm_hoist_leaves!(statements, x, scope, state, j, counter=Ref(0))
    leaf(a) = _sb_hmm_hoist_leaves!(statements, a, scope, state, j, counter)
    if Meta.isexpr(x, :call) && _sb_hmm_dotted_operator(first(x.args))
        return Expr(:call, first(x.args), map(leaf, x.args[2:end])...)
    elseif _brm_is_broadcast_call(x)
        return _sb_cell_broadcast_call(first(x.args), map(leaf, x.args[2].args), scope)
    elseif (Meta.isexpr(x, :call, 2) && x.args[1] in (:transpose, :permutedims)) ||
            Meta.isexpr(x, Symbol("'"), 1)
        return Expr(:call, :transpose, leaf(last(x.args)))
    end
    value = _sb_cell_value(x, scope)
    value isa Union{Symbol,Real} && return value
    name = Symbol(:brm_hmm_emission_, state, :_, j, :_, counter[] += 1)
    push!(statements, Expr(:(=), name, value))
    name
end

_sb_is_cell_hidden_markov(x, scope) = Meta.isexpr(x, :call, 3) && x.args[1] === :~ &&
    Meta.isexpr(x.args[3], :call) && _sb_cell_binding(scope, first(x.args[3].args)) === HiddenMarkov
