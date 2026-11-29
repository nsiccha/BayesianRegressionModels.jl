# Moved from src/sb_vocabulary.jl: the definitions that use StanBlocks.

_brm_stan_token(name::Symbol) =
    isdefined(StanBlocks, name) ? getfield(StanBlocks, name) : nothing

_brm_stan_builtin(name::Symbol) =
    isdefined(StanBlocks.builtin, name) ? getfield(StanBlocks.builtin, name) : nothing

_brm_stan_builtin_ref(name::Symbol) = GlobalRef(StanBlocks.builtin, name)

# The tokens are compared by identity. Their types are whatever StanBlocks
# makes them (singleton function types, or a shared value-family type), so one
# method per distinct type keeps two tokens of one type from overwriting each
# other's method.
const _BRM_STAN_FAMILY_TOKENS = (normal=StanBlocks.normal,
    student_t=StanBlocks.student_t, weighted=StanBlocks.weighted,
    censored=StanBlocks.censored, truncated=StanBlocks.truncated,
    interval_censored=StanBlocks.interval_censored)

for T in unique(map(typeof, values(_BRM_STAN_FAMILY_TOKENS)))
    @eval function _brm_stan_family(callable::$T)
        for (name, token) in pairs(_BRM_STAN_FAMILY_TOKENS)
            callable === token && return name
        end
        nothing
    end
end

_brm_stan_value_family_label(callable::StanBlocks.ValueFamily) = callable.label

_brm_stan_family_support(f::Function, typed_args...) =
    StanBlocks.family_support(f, typed_args...)

Base.@nospecializeinfer function _brm_stan_unconditioned_generative(
        @nospecialize(brmi::BRMI); kwargs...)
    sb = SBBRMI(brmi; kwargs...)
    _sb_observation_triage(sb).bound > 0 ? nothing : generative_plan(sb)
end

Base.@nospecializeinfer function _brm_stan_unbound_observations(
        @nospecialize(brmi::BRMI); kwargs...)
    _sb_observation_triage(SBBRMI(brmi; kwargs...)).unbound
end

_brm_stan_sampled_parameters(model::StanBlocks.SlicModel) =
    [o.name for o in StanBlocks.stan_descriptor(model).outputs if o.kind === :parameter]

_brm_stan_param_unc_names(model::BridgeStan.StanModel) = BridgeStan.param_unc_names(model)
_brm_stan_param_names(model::BridgeStan.StanModel; kwargs...) = BridgeStan.param_names(model; kwargs...)
_brm_stan_param_constrain(model::BridgeStan.StanModel, y; kwargs...) =
    BridgeStan.param_constrain(model, y; kwargs...)

_brm_stan_ref(name::Symbol) = GlobalRef(StanBlocks, name)

# BRM's SLIC submodels (`popefs`, `ranef_intercept`, …) and Stan functions are
# this module's. A model built for a caller's module
# (`SBBRMI(brmi; mod=@__MODULE__)`) names them by symbol in its emitted body,
# and BRM no longer exports them into that module. So each call head naming one
# that the caller's module does not bind itself is resolved here:
# - a submodel becomes the value, which StanBlocks embeds as the named one,
#   binding its data through the call's keywords (StanBlocks `_forward_head`).
#   A `GlobalRef` would trace it before the keywords reach it ("Could not find
#   X in model");
# - a function becomes a `GlobalRef` into this module, which StanBlocks traces
#   as the function.
# A binding of the same name in the caller's module keeps its symbol, and so
# still comes first, as before. `_sb_plan_head` reads either form back as the
# name, so the generative plan sees the family BRM's tables are keyed by.
const _SB_OWN_NAMES = Ref{Set{Symbol}}()
function _sb_own_names()
    isassigned(_SB_OWN_NAMES) && return _SB_OWN_NAMES[]
    own = Set{Symbol}()
    for name in names(@__MODULE__; all=true, imported=false)
        isdefined(@__MODULE__, name) || continue
        value = getfield(@__MODULE__, name)
        (value isa StanBlocks.SlicModel || value isa StanBlocks.SubmodelFn ||
            (value isa Function && parentmodule(value) === @__MODULE__)) && push!(own, name)
    end
    _SB_OWN_NAMES[] = own
end
_sb_qualify_own(x, own, mod) = x
function _sb_qualify_own(x::Expr, own, mod)
    x.head === :quote && return x
    args = Any[_sb_qualify_own(a, own, mod) for a in x.args]
    if x.head === :call && !isempty(args) && args[1] isa Symbol && args[1] in own &&
            !isdefined(mod, args[1])
        value = getfield(@__MODULE__, args[1])
        args[1] = value isa Union{StanBlocks.SlicModel,StanBlocks.SubmodelFn} ? value :
            GlobalRef(@__MODULE__, args[1])
    end
    Expr(x.head, args...)
end
const _SB_OWN_SUBMODELS = Ref{IdDict{Any,Symbol}}()
function _sb_own_submodels()
    isassigned(_SB_OWN_SUBMODELS) && return _SB_OWN_SUBMODELS[]
    _SB_OWN_SUBMODELS[] = IdDict{Any,Symbol}(getfield(@__MODULE__, name) => name
        for name in _sb_own_names()
        if getfield(@__MODULE__, name) isa Union{StanBlocks.SlicModel,StanBlocks.SubmodelFn})
end
_sb_plan_head(head::GlobalRef) = head.mod === (@__MODULE__) && head.name in _sb_own_names() ? head.name : head
_sb_plan_head(head::Union{StanBlocks.SlicModel,StanBlocks.SubmodelFn}) = get(_sb_own_submodels(), head, head)
# Every SlicModel the Stan backend builds goes through here.
_sb_slic(body, data, mod::Module, rest...) = StanBlocks.SlicModel(
    mod === (@__MODULE__) ? body : _sb_qualify_own(body, _sb_own_names(), mod), data, mod, rest...)

function brm_stan_submodel(name::Symbol)
    name in _sb_own_names() || throw(ArgumentError(
        "brm_stan_submodel(:$name): BRM defines no SLIC submodel `$name`"))
    getfield(@__MODULE__, name)
end
