# BRM owns the completion geometry and its statistical correction. Base-law
# arithmetic comes only from the public RKPPL distribution graph hook.
_rk_density_argument(argument, index) = :($argument isa Real ? $argument : $argument[$index])

# A failed parameter check in the native graph rejects just this proposal.
# In particular a DomainError raised while *computing* the argument must
# still propagate, so do not catch errors around the density evaluation.
struct _NegativeBinomial2Failure <: ReactiveKernels.NumericalFailure
    parameter::Symbol
    value::Float64
end
function Base.showerror(io::IO, err::_NegativeBinomial2Failure)
    print(io, "NegativeBinomial2: ", err.parameter, " must be finite and positive, got ", err.value)
end

ReactiveKernels.@traceable _valid_nb2_parameter(x) = isfinite(x) && x > zero(x)
function _rk_nb2_mu(mu)
    _valid_nb2_parameter(mu) || throw(_NegativeBinomial2Failure(:mu, mu))
    mu
end
function _rk_nb2_phi(phi)
    _valid_nb2_parameter(phi) || throw(_NegativeBinomial2Failure(:phi, phi))
    phi
end

# BRM owns this constructor; RK owns the mean/dispersion count-law graph.
function ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM.NegativeBinomial2}, args::Tuple)
    length(args) == 2 || return nothing
    mu = Expr(:call, GlobalRef(@__MODULE__, :_rk_nb2_mu), Expr(:call, :Float64, args[1]))
    phi = Expr(:call, GlobalRef(@__MODULE__, :_rk_nb2_phi), Expr(:call, :Float64, args[2]))
    Expr(:call, GlobalRef(DistributionKernelSources, :negative_binomial2), mu, phi)
end

function _rk_density_score(F, arguments::Tuple, value)
    if BRM._brm_lower_family(F)
        isempty(arguments) && return nothing
        lower, base_arguments = first(arguments), Base.tail(arguments)
        base = BRM._brm_lower_base(F)
        object = ReactiveKernelsPPL.sampling_distribution_graph(base, base_arguments)
        object isa Expr || return nothing
        normalizer = BRM._brm_lower_normalized(F) ?
            :($lower > $(BRM._brm_lower_floor(base)) ? $object.logccdf($lower) : 0.0) : 0.0
        return :(isfinite($lower) && $value >= $lower ?
            $object.logpdf($value) - $normalizer : -Inf)
    end
    object = ReactiveKernelsPPL.sampling_distribution_graph(F, arguments)
    object isa Expr || return nothing
    :($object.logpdf($value))
end

function _rk_density_sum(F, arguments::Tuple, value)
    at = Tuple(_rk_density_argument(arg, :j) for arg in arguments)
    score = _rk_density_score(F, at, :($value[j]))
    score === nothing && return nothing
    # Only extents enter the validation helper, so it does not obscure a
    # law argument's elementwise footprint or numerical arithmetic.
    lengths = [:($arg isa Real ? length($value) : length($arg)) for arg in arguments]
    indices = Expr(:call, GlobalRef(BRM, :_brm_density_indices), :(length($value)),
        Expr(:tuple, lengths...))
    quote
        density_indices = $indices
        density_terms = ReactiveKernels.plate(density_indices) do j
            $score
        end
        sum(density_terms)
    end
end

module _RKDensityScope
import ReactiveKernels
end

function _rk_density_assignment(entry, inputs, body)
    statements = Meta.isexpr(body, :block) ?
        filter(x -> !(x isa LineNumberNode), body.args) : Any[body]
    statements[end] = Expr(:return, last(statements))
    Expr(:(=), Expr(:call, entry, inputs...), Expr(:block, statements...))
end
_rk_density_definition(entry, inputs, body) = Expr(:macrocall, Symbol("@kernel"),
    LineNumberNode(0), _rk_density_assignment(entry, inputs, body))

function _rk_density_spec(inputs, body; valid=nothing, bindings=(;))
    body === nothing && return nothing
    # Keep the density behind the validity check as a child. An invalid
    # input must never reach the score or its derivative.
    if valid !== nothing
        child = _rk_density_assignment(:brm_owned_valid_density, inputs, body)
        brm_owned_valid_density = KernelSpec(child; mod=_RKDensityScope, bindings)
        bindings = (; bindings..., brm_owned_valid_density)
        call = Expr(:call, :brm_owned_valid_density, inputs...)
        body = :($valid ? $call : -Inf)
    end
    KernelSpec(_rk_density_assignment(:brm_owned_density, inputs, body);
        mod=_RKDensityScope, bindings)
end

# Probability on (lower, upper], including one-sided and unbounded limits
# (`nothing`: the side has no bound). Use the public law endpoints and the
# better-conditioned tail subtraction.
function _rk_family_by_logmass(object, lower, upper)
    lower === nothing && upper === nothing && return 0.0
    lower === nothing && return :($upper == Inf ? 0.0 : $object.logcdf($upper))
    upper === nothing && return :($lower == -Inf ? 0.0 : $object.logccdf($lower))
    sub = GlobalRef(BRM.LogExpFunctions, :logsubexp)
    :($lower == -Inf ? ($upper == Inf ? 0.0 : $object.logcdf($upper)) :
      $upper == Inf ? $object.logccdf($lower) :
      $object.logcdf($upper) < -log(2.0) ?
        $sub($object.logcdf($upper), $object.logcdf($lower)) :
        $sub($object.logccdf($lower), $object.logccdf($upper)))
end

function _rk_family_by_score(Fs, arities, normalized, value, code, lower, upper, args...)
    offset = 0
    terms = Any[]
    for (F, arity, normal) in zip(Fs.parameters, arities, normalized)
        arguments = args[offset+1:offset+arity]
        offset += arity
        object = ReactiveKernelsPPL.sampling_distribution_graph(F, arguments)
        object isa Expr || return nothing
        score = :($object.logpdf($value))
        normal && (score = :($score - $(_rk_family_by_logmass(object, lower, upper))))
        push!(terms, score)
    end
    body = foldr(((k, term), rest) -> :($code == $k ? $term : $rest),
        collect(enumerate(terms)); init=:(-Inf))
    :($lower <= $value <= $upper ? $body : -Inf)
end

ReactiveKernelsPPL.sampling_distribution_graph(
        ::Type{<:BRM._BRMFamilyByDensity{Fs,Ar,Nm}}, args::Tuple) where {Fs,Ar,Nm} =
    ReactiveKernelsPPL.sampling_distribution_graph(BRM._BRMFamilyByLaw{Fs,Ar,Nm}, args)
function ReactiveKernelsPPL.sampling_distribution_graph(
        ::Type{<:BRM._BRMFamilyByLaw{Fs,Ar,Nm}}, args::Tuple) where {Fs,Ar,Nm}
    ports = (:code, :lower, :upper, ntuple(j -> Symbol(:argument_, j), length(args)-3)...)
    scalar = _rk_family_by_score(Fs, Ar, Nm, :value, ports...)
    at = Tuple(_rk_density_argument(port, :j) for port in ports)
    vector = _rk_family_by_score(Fs, Ar, Nm, :(value[j]), at...)
    (scalar === nothing || vector === nothing) && return nothing
    lengths = [:($port isa Real ? length(value) : length($port)) for port in ports]
    indices = Expr(:call, GlobalRef(BRM, :_brm_density_indices), :(length(value)),
        Expr(:tuple, lengths...))
    body = quote
        if value isa Real
            $scalar
        else
            density_indices = $indices
            terms = ReactiveKernels.plate(density_indices) do j
                $vector
            end
            sum(terms)
        end
    end
    _rk_density_spec((:value, ports...), body)
end

# The score of one law of a response, under the response's bounds (`nothing`
# where a side has none), or `nothing` where the graph endpoints do not give it.
# The bounds' score equals `logpdf` of Distributions' `truncated` and `censored`
# law and its `logdiffcdf`, whose reverse gradient is NaN where a bound meets
# the end of the law's support (0 or Inf for a Gamma).
function _rk_family_by_response_score(law, value, kind, lower, upper)
    # Nested constructor graphs are left to their owning public mapping.
    any(arg -> arg isa NamedTuple, law.arguments) && return nothing
    object = ReactiveKernelsPPL.sampling_distribution_graph(law.constructor, law.arguments)
    object isa Expr || return nothing
    density = :($object.logpdf($value))
    kind === nothing && return density
    # The tails leave out an atom at the lower bound, which a truncated
    # discrete law counts: those keep the native constructors.
    law.constructor isa Type && law.constructor <: BRM.ContinuousUnivariateDistribution &&
        _rk_graph_has_log_tails(object) || return nothing
    if kind === :truncated
        score = :($density - $(_rk_family_by_logmass(object, lower, upper)))
        upper === nothing || (score = :($value <= $upper ? $score : -Inf))
        lower === nothing || (score = :($lower <= $value ? $score : -Inf))
        return score
    elseif kind === :censored
        score = density
        upper === nothing || (score = :($value < $upper ? $score :
            $value == $upper ? $object.logccdf($upper) : -Inf))
        lower === nothing || (score = :($lower < $value ? $score :
            $lower == $value ? $object.logcdf($lower) : -Inf))
        lower === nothing || upper === nothing ||
            (score = :($lower == $value == $upper ? 0.0 : $score))
        return score
    elseif kind === :interval_censored && upper !== nothing
        # The response is the interval's lower end: the mass on (value, upper].
        return :($value < $upper ? $(_rk_family_by_logmass(object, value, upper)) : -Inf)
    end
    nothing
end

function _rk_graph_has_log_tails(object)
    head = first(object.args)
    head isa GlobalRef || return false
    law = getfield(head.mod, head.name)
    applicable(ReactiveKernels.kernel_endpoint_names, law) &&
        issubset((:logcdf, :logccdf), ReactiveKernels.kernel_endpoint_names(law))
end

function BRM._rk_family_by_response_source!(defs, bindings, entry, ports, laws::Tuple,
        kind, weight)
    lower, upper = (port in ports ? port : nothing for port in (:lower, :upper))
    terms = map(laws) do law
        score = _rk_family_by_response_score(law, :value, kind, lower, upper)
        score === nothing ? nothing : weight === nothing ? score : :($weight * $score)
    end
    any(isnothing, terms) && return nothing
    body = foldr(((k, term), rest) -> :(code == $k ? $term : $rest),
        collect(enumerate(terms))[1:end-1]; init=last(terms))
    definition = _rk_density_definition(entry, (:value, ports...), body)
    push!(defs, _rk_density_source_bindings!(bindings, entry, definition))
    true
end

function ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMShares{F}}, args::Tuple) where {F}
    length(args) >= 2 || return nothing
    law_args = ntuple(j -> Symbol(:argument_, j), length(args)-2)
    _rk_density_spec((:value, :n, :total, law_args...), _rk_density_sum(F, law_args, :value))
end

function ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMGroupedShares{F}}, args::Tuple) where {F}
    length(args) >= 2 || return nothing
    law_args = ntuple(j -> Symbol(:argument_, j), length(args)-2)
    _rk_density_spec((:value, :ends, :residuals, law_args...), _rk_density_sum(F, law_args, :value))
end

function ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMLowerLaw{F,N}}, args::Tuple) where {F,N}
    isempty(args) && return nothing
    law_args = ntuple(j -> Symbol(:argument_, j), length(args)-1)
    _rk_density_spec((:value, :lower, law_args...),
        _rk_density_sum(BRM._BRMLowerLaw{F,N}, (:lower, law_args...), :value))
end

function ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMLowerShares{F}}, args::Tuple) where {F}
    length(args) >= 3 || return nothing
    law_args = ntuple(j -> Symbol(:argument_, j), length(args)-3)
    density = _rk_density_sum(F, (:lower, law_args...), :value)
    density === nothing && return nothing
    valid = Expr(:call, GlobalRef(BRM, :_brm_lower_shares_valid), :total, :lower, :(length(value)))
    _rk_density_spec((:value, :n, :total, :lower, law_args...), density; valid)
end

function ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMLowerGroupedShares{F}}, args::Tuple) where {F}
    length(args) >= 3 || return nothing
    law_args = ntuple(j -> Symbol(:argument_, j), length(args)-3)
    density = _rk_density_sum(F, (:lower, law_args...), :value)
    density === nothing && return nothing
    valid = Expr(:call, GlobalRef(BRM, :_brm_lower_grouped_valid), :ends, :residuals, :lower)
    _rk_density_spec((:value, :ends, :residuals, :lower, law_args...), density; valid)
end

function _rk_entry_weight_definition(entry, F, n)
    n < 0 && return nothing
    args = ntuple(j -> Symbol(:argument_, j), n)
    density = _rk_density_score(F, args, :value)
    density === nothing && return nothing
    normal = _rk_density_score(BRM.Normal, (0.0, 1.0), :z)
    _rk_density_definition(entry, (:z, :value, args...), :($density + z - $normal))
end

function _rk_group_weight_definition(entry, F, n)
    n < 0 && return nothing
    args = ntuple(j -> Symbol(:argument_, j), n)
    density = _rk_density_sum(F, args, :value)
    density === nothing && return nothing
    normal = _rk_density_score(BRM.Normal, (0.0, 1.0), :(z[k]))
    jacobian = BRM._brm_lower_family(F) ?
        Expr(:call, GlobalRef(BRM, :_brm_lower_shares_logjac), :z, :total, first(args)) :
        :(sum(log.(value)) - log(total))
    body = quote
        $(density.args[1:end-1]...)
        density = $(last(density.args))
        reference_indices = eachindex(z)
        reference_terms = ReactiveKernels.plate(reference_indices) do k
            $normal
        end
        density + $jacobian - sum(reference_terms)
    end
    inputs = (:z, :value, :total, args...)
    if BRM._brm_lower_family(F)
        valid = Expr(:call, GlobalRef(BRM, :_brm_lower_shares_valid), :total, first(args), :(length(value)))
        helper = Symbol(entry, :_valid_density)
        call = Expr(:call, helper, inputs...)
        return [_rk_density_definition(helper, inputs, body),
            _rk_density_definition(entry, inputs, :($valid ? $call : -Inf))]
    end
    [_rk_density_definition(entry, inputs, body)]
end

# An emitted program may run in an application which does not import the
# distribution package. Bind the public mapping's global leaves explicitly,
# so printing and reparsing the definition preserves the same identities.
function _rk_density_source_bindings!(bindings, entry, definition)
    names = Dict{GlobalRef,Symbol}()
    function bind(node)
        if node isa GlobalRef
            return get!(names, node) do
                name = Symbol(entry, :_graph_leaf_, length(names)+1)
                push!(bindings, name => getfield(node.mod, node.name))
                name
            end
        end
        node isa Expr || return node
        Expr(node.head, map(bind, node.args)...)
    end
    bind(definition)
end

function BRM._rk_callable_source!(definitions, bindings, entry,
        ::BRM._BRMLowerEntryWeight{F,N}) where {F,N}
    definition = _rk_entry_weight_definition(entry, F, N)
    definition === nothing && return nothing
    push!(definitions, _rk_density_source_bindings!(bindings, entry, definition))
    true
end

function BRM._rk_callable_source!(definitions, bindings, entry,
        ::BRM._BRMGroupShareWeight{F,N}) where {F,N}
    source = _rk_group_weight_definition(entry, F, N)
    source === nothing && return nothing
    block = _rk_density_source_bindings!(bindings, entry, Expr(:block, source...))
    append!(definitions, block.args)
    true
end
