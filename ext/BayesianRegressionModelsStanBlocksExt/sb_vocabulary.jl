# Moved from src/sb_vocabulary.jl: the definitions that use StanBlocks.
# `_brm_stan_token` and the other wrappers of src/stan_vocabulary.jl ask the
# `…_loaded` function, so that is the one to add a method to.

_brm_stan_token_loaded(name::Symbol) =
    isdefined(StanBlocks, name) ? getfield(StanBlocks, name) : nothing

_brm_stan_builtin_loaded(name::Symbol) =
    isdefined(StanBlocks.builtin, name) ? getfield(StanBlocks.builtin, name) : nothing

_brm_stan_builtin_ref_loaded(name::Symbol) = GlobalRef(StanBlocks.builtin, name)

# The tokens are compared by identity. Their types are whatever StanBlocks
# makes them (singleton function types, or a shared value-family type), so one
# method per distinct type keeps two tokens of one type from overwriting each
# other's method.
const _BRM_STAN_FAMILY_TOKENS = (normal=StanBlocks.normal,
    student_t=StanBlocks.student_t, weighted=StanBlocks.weighted,
    censored=StanBlocks.censored, truncated=StanBlocks.truncated,
    interval_censored=StanBlocks.interval_censored)

for T in unique(map(typeof, values(_BRM_STAN_FAMILY_TOKENS)))
    @eval function _brm_stan_family_loaded(callable::$T)
        for (name, token) in pairs(_BRM_STAN_FAMILY_TOKENS)
            callable === token && return name
        end
        nothing
    end
end

_brm_stan_value_family_label_loaded(callable::StanBlocks.ValueFamily) = callable.label

_brm_stan_submodel_loaded(::Union{StanBlocks.SlicModel,StanBlocks.SubmodelFn}) = true

# SLIC's own sampling dispatch: a registered family resolves `lpxf_expr` to a
# method more specific than the generic fallback, which no formula term does.
_brm_stan_observation_family_loaded(f::Function) =
    which(StanBlocks.lpxf_expr, Tuple{typeof(f)}) !== which(StanBlocks.lpxf_expr, Tuple{Any})

_brm_stan_family_support_loaded(f::Function, typed_args...) =
    StanBlocks.family_support(f, typed_args...)

# StanBlocks refuses a call it cannot type.
_brm_stan_probe_argument(x) = x
# A do-block is a function-valued argument of the library operator. Construct
# its authored function in its lexical module, without invoking it: the public
# query reads the outer operator's signature, not the closure's captured values.
_brm_stan_probe_argument(body::_BRMInlineBody) =
    Core.eval(_brm_inline_scope(body), _brm_inline_expr(body))
function _brm_stan_return_shape(f::Function, args::Tuple; kwargs...)
    typed_args = map(_brm_stan_probe_argument, args)
    typed_kwargs = map(_brm_stan_probe_argument, (; kwargs...))
    dims = StanBlocks.stan_size(StanBlocks.return_type_of(f, typed_args...; typed_kwargs...))
    all(StanBlocks.hasvalue, dims) || return nothing
    Tuple(Int(StanBlocks.getvalue(dim)) for dim in dims)
end

_brm_stan_param_unc_names(model::BridgeStan.StanModel) = BridgeStan.param_unc_names(model)
_brm_stan_param_names(model::BridgeStan.StanModel; kwargs...) = BridgeStan.param_names(model; kwargs...)
_brm_stan_param_constrain(model::BridgeStan.StanModel, y; kwargs...) =
    BridgeStan.param_constrain(model, y; kwargs...)

_brm_stan_ref(name::Symbol) = GlobalRef(StanBlocks, name)

# BRM's SLIC submodels (`popefs`, `ranef_intercept`, …) and Stan functions are
# this module's. A model built for a caller's module
# (`SBBRMI(brmi; mod=@__MODULE__)`) names them by symbol in its emitted body,
# and BRM no longer exports them into that module. So each call head naming one
# that the caller's module does not bind itself becomes a `GlobalRef` into this
# module. StanBlocks embeds a submodel called through it like its name, binding
# its data through the call's keywords, and traces a function as the function
# (StanBlocks 0.2.72). A binding of the same name in the caller's module keeps
# its symbol, and so still comes first, as before. `_sb_plan_head` reads the
# `GlobalRef` back as the name, so the generative plan sees the family BRM's
# tables are keyed by.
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
        args[1] = GlobalRef(@__MODULE__, args[1])
    end
    Expr(x.head, args...)
end
_sb_plan_head(head::GlobalRef) = head.mod === (@__MODULE__) && head.name in _sb_own_names() ? head.name : head
# Every SlicModel the Stan backend builds goes through here.
_sb_slic(body, data, mod::Module, rest...; derived=(;)) = StanBlocks.SlicModel(
    mod === (@__MODULE__) ? body : _sb_qualify_own(body, _sb_own_names(), mod),
    data, mod, rest...; derived)

# A body rewrite or a new binding of the same program keeps the producer's
# declarations. A component can move some of its data into caller keywords.
function _sb_slic(body, data, base::StanBlocks.SlicModel)
    derived = (; (k => v for (k, v) in pairs(base.derived) if haskey(data, k))...)
    _sb_slic(body, data, base.mod, base.observations; derived)
end

function brm_stan_submodel(name::Symbol)
    name in _sb_own_names() || throw(ArgumentError(
        "brm_stan_submodel(:$name): BRM defines no SLIC submodel `$name`"))
    getfield(@__MODULE__, name)
end
