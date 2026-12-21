# `@observe` clauses and their `observe(collection, s, trajectory)` call were
# removed (decision `1k4xog5`, principle `explicit-model-iteration`): they hid
# the subject loop behind four positional names. A model that still writes
# either is refused with the explicit spelling of the same model.
_brm_is_observer(st) = Meta.isexpr(st, :macrocall) && first(st.args) === Symbol("@observe")
_brm_observe_call(st) = isxcall(st, :observe)

const _BRM_OBSERVE_REMOVED = """
`@observe` clauses and their `observe(collection, s, trajectory)` call were \
removed. Pass the subject trajectory to the component as an ordinary argument \
and score the readings in the component's own subject plate:

    @brm function reading(entry, trajectory)
        shift ~ Normal(0, 1)
        @plate for s in eachindex(entry.y)
            loc[s] = trajectory[s] .+ shift
            entry.y[s] .~ Normal.(loc[s], 1)
        end
        return (; shift, loc)
    end

The parent computes `trajectory[s]` in its `@plate` and calls \
`channels[entry.id] ~ reading(entry, trajectory)`. Where the clause read \
`member`, use the component's own value (`curve[entry.pick[s]]` for \
`member.curve[entry.pick[s]]`), and choose a family with an ordinary `if` on \
the record."""

# The location of the first `@observe` clause in a component's `source` or,
# with `calls`, of the first `observe(...)` call in a caller's `source`.
function _brm_observe_site(ex, calls, location=nothing)
    ex isa Expr || return nothing
    for arg in ex.args
        if arg isa LineNumberNode
            location = arg
        elseif !calls && _brm_is_observer(arg)
            return something(arg.args[2], location, Some(nothing))
        elseif calls && _brm_observe_call(arg)
            return location
        else
            found = _brm_observe_site(arg, calls, location)
            isnothing(found) || return found
        end
    end
    nothing
end

function _brm_refuse_observe(source; calls)
    location = _brm_observe_site(source, calls, nothing)
    isnothing(location) && return nothing
    at = location isa LineNumberNode ? " (at $(location.file):$(location.line))" : ""
    throw(ArgumentError("@brm$at: " * _BRM_OBSERVE_REMOVED))
end

# The field `record.field` names, or `nothing` for any other expression.
function _brm_record_field_name(ex, record)
    Meta.isexpr(ex, :., 2) && first(ex.args) === record && last(ex.args) isa QuoteNode ?
        last(ex.args).value : nothing
end
