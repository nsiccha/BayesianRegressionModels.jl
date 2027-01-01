# User labels are presentation metadata, not inferred units or transforms.
_brmd_escape(s) = replace(string(s), "\\" => "\\textbackslash{}", "_" => "\\_",
    "{" => "\\{", "}" => "\\}", "%" => "\\%", "#" => "\\#", "&" => "\\&",
    "\$" => "\\\$", "^" => "\\textasciicircum{}", "~" => "\\textasciitilde{}")
_brmd_identifier(x) = "\\mathrm{" * _brmd_escape(x) * "}"

"""
    brm_description_symbol(context, name::Symbol)

Return the LaTeX notation bound to an actual logical name. Default identifiers
are escaped. An explicit notation `symbol` is trusted caller-supplied LaTeX.
"""
function brm_description_symbol(context::BRMDescriptionContext, name::Union{Symbol,Tuple})
    texts=get(context.provenance,:description_texts,nothing)
    fallback=name isa Symbol && name in get(context.provenance,:cell_names,()) ?
        _brmd_identifier(string(context.provenance.cell_owner)*"."*string(name)) :
        _brmd_identifier(name isa Symbol && !isnothing(texts) ? _brm_shown_name(texts.names,name) : name)
    found = filter(n -> n.name == name, context.notation)
    isempty(found) || return get(only(found), :symbol, fallback)
    fallback
end

"""
    brm_description_math(context, argument)

Render any public argument/reference/component as escaped LaTeX using the
context's notation. Rendering an unknown call does not establish coverage.
"""
function brm_description_math(c::BRMDescriptionContext,x::BRMDescriptionReference)
    x.axis === :plate_index && return _brmd_plate_index_math(x.name)
    x.logical isa Tuple && any(n -> n.name==x.logical,c.notation) &&
        return brm_description_symbol(c,x.logical)
    if x.logical isa Tuple && length(x.logical) >= 4 && first(x.logical) === :member &&
            get(c.provenance,:member,nothing) == x.logical[2:3]
        return brm_description_math(c,BRMDescriptionReference(x.name,x.axis,x.logical[4:end]))
    end
    if x.axis===:cell
        output=_brmd_plate_output_math(c,x.name)
        isnothing(output) || return output
    end
    aliases=filter(b -> x.axis!==:cell && b.name===x.name && b.role in (:alias,:constant),c.bindings)
    if !isempty(aliases)
        value=only(aliases).value
        # Drop this alias before following it. This terminates identity aliases,
        # longer alias cycles and cycles through deterministic expressions.
        remaining=Tuple(b for b in c.bindings if b.name!==x.name)
        localcontext=BRMDescriptionComponent(c.id,c.kind,c.callable,c.arguments,c.keywords,
            c.axes,c.outputs,c.priors,c.fitted_constants,c.children,c.provenance,c.notation,remaining)
        # A `@plate` cell's input is what the authored cell reads at its index.
        read=only(aliases).role===:alias ? _brmd_plate_read_of(c,x.name) : nothing
        isnothing(read) || return _brmd_plate_read_math(localcontext,read,value)
        isequal(value,x) || return brm_description_math(localcontext,value)
    end
    any(n->n.name==x.name && haskey(n,:symbol),c.notation) &&
        return brm_description_symbol(c,x.name)
    x.logical isa Symbol && any(n->n.name==(:parameter,x.logical),c.notation) &&
        return brm_description_symbol(c,(:parameter,x.logical))
    x.logical isa Symbol && any(n->n.name==(:prepared_data,x.logical),c.notation) &&
        return brm_description_symbol(c,(:prepared_data,x.logical))
    x.logical isa Tuple && first(x.logical)===:allocation && length(x.logical)>=4 &&
        return _brmd_allocation_scale_math(x.logical)
    x.axis===:covariance && x.logical isa Tuple && last(x.logical)===:cholesky_scale &&
        return "C_{"*_brmd_block_math(c,x.logical[1:end-1])*"}"
    # A Student-t block's level mixing weight, as in its scale-mixture equation.
    x.logical isa Tuple && first(x.logical)===:random_effect && last(x.logical)===:mixing_weights &&
        return "w_{"*_brmd_block_math(c,x.logical[1:end-1])*",i}"
    # A block SD margin, as in D=diag(SD); exact-total blocks have one margin.
    x.logical isa Tuple && first(x.logical)===:random_effect && length(x.logical)>=3 &&
        x.logical[end-1]===:sd && return "\\mathrm{SD}_{"*_brmd_block_math(c,x.logical[1:end-2])*
            (x.logical[end]==1 ? "" : ","*string(x.logical[end]))*"}"
    brm_description_symbol(c,x.name)
end


for f in (adjoint,transpose)
    @eval _brmd_call_math(::$(typeof(f)),args,_kwargs,_c) =
        "\\left("*only(args)*"\\right)^{\\mathsf T}"
    @eval _brmd_builtin_call(::$(typeof(f)),c)=BRMDescriptionFragment(
        prose=(_brmd_text(c,:transposition),),covers=(c.id,))
end
function _brmd_call_math(::typeof(range),args,kwargs,c)
    "\\operatorname{range}\\left("*join((args...,
        (_brmd_identifier(k)*"="*brm_description_math(c,v) for (k,v) in pairs(kwargs))...),",")*"\\right)"
end
_brmd_builtin_call(::typeof(range),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:range_grid),),
    equations=("r_k=a+(k-1)d,\\quad k=1,\\ldots,n",),covers=(c.id,))
_brmd_call_math(::typeof(constant),args,_kwargs,_c) =
    "\\operatorname{constant}\\left("*only(args)*"\\right)"
# A constant the emitted model never reads has no fitted record to report.
function _brmd_builtin_call(::typeof(constant),c)
    owner=c.provenance.owner
    fitted=[k.value.value for k in c.fitted_constants if k.kind===:constant && k.input===owner]
    prose=isempty(fitted) ? _brmd_text(c,:constant;owner,expression=only(c.arguments)) :
        _brmd_text(c,:constant_fitted;owner,expression=only(c.arguments),value=only(fitted))
    BRMDescriptionFragment(prose=(prose,),covers=(c.id,))
end
_brmd_call_math(::Colon,args,_kwargs,_c)="\\operatorname{range}\\left("*join(args,",")*"\\right)"
_brmd_builtin_call(::Colon,c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:colon_range),),covers=(c.id,))
brm_description_math(c::BRMDescriptionContext, x::Number) = _brmd_number(c,x)
brm_description_math(_c::BRMDescriptionContext, x::AbstractString) =
    "\\text{" * _brmd_escape(x) * "}"
brm_description_math(c::BRMDescriptionContext, xs::Tuple) =
    "\\left[" * join((brm_description_math(c,x) for x in xs), ", ") * "\\right]"
brm_description_math(_c::BRMDescriptionContext, x::Symbol) = _brmd_identifier(x)
# The whole dimension of an index, `state[:, 1]`: ${state}_{{:},1}$.
brm_description_math(_c::BRMDescriptionContext, ::Colon) = "{:}"
function brm_description_math(c::BRMDescriptionContext,x::NamedTuple)
    haskey(x,:size) && haskey(x,:values) && return "\\operatorname{"*_brmd_text(c,:math_reshape)*"}\\left("*
        brm_description_math(c,x.values)*","*join(x.size,",")*"\\right)"
    all(k->haskey(x,k),(:callable,:arguments,:keywords)) && return _brmd_applied_math(x.callable,
        map(a->brm_description_math(c,a),x.arguments),x.keywords,c)
    haskey(x,:columns) && return brm_description_math(c,x.columns)
    "\\left\\{"*join((_brmd_identifier(k)*"="*brm_description_math(c,v) for (k,v) in pairs(x)),";\\,")*"\\right\\}"
end
brm_description_math(_c::BRMDescriptionContext, x) = _brmd_identifier(string(x))
_brmd_is_maybe_index(_f) = false
_brmd_inline_link(_f) = false

brm_description_math(_c::BRMDescriptionContext,x::Union{Function,Type}) =
    _brmd_identifier(_brmd_callable_name(x))

function brm_description_math(c::BRMDescriptionContext, x::BRMDescriptionComponent)
    x.callable===kernel && return _brmd_kernel_math(c,x)
    if x.kind===:syntax
        if x.callable===:ref
            return "{"*brm_description_math(c,first(x.arguments))*"}_{"*
                join((brm_description_math(c,a) for a in x.arguments[2:end]),",")*"}"
        elseif x.callable in (:tuple,:vect)
            return "\\left["*join((brm_description_math(c,a) for a in x.arguments),", ")*"\\right]"
        elseif x.callable===:(=) && first(x.arguments) isa BRMDescriptionReference
            return _brmd_cell_name_math(c,first(x.arguments).name)*"="*brm_description_math(c,last(x.arguments))
        elseif x.callable===:return
            return brm_description_math(c,only(x.arguments))
        elseif x.callable===:. && length(x.arguments)==2
            base,field=x.arguments
            base isa NamedTuple && field isa Symbol && haskey(base,field) &&
                return brm_description_math(c,base[field])
            return brm_description_math(c,base)*"."*brm_description_math(c,field)
        end
    end
    get(x.provenance,:concatenation,false) &&
        return "\\left["*join((brm_description_math(c,a) for a in x.arguments),";\\ ")*"\\right]"
    _brmd_dotted_array_call(x) && return _brmd_identifier(_brmd_call_name(x))*
        "\\left("*join((brm_description_math(c,a) for a in x.arguments),", ")*"\\right)"
    if x.callable===sum
        rows=_brmd_plate_sum_math(c,x)
        isnothing(rows) || return rows
    end
    if _brmd_is_maybe_index(x.callable)
        value=first(x.arguments)
        (value isa Number || value isa BRMDescriptionReference && value.axis===:scalar) &&
            return brm_description_math(c,value)
    end
    _brmd_predicate(x) && return "\\mathbf 1\\{"*_brmd_proposition_math(c,x)*"\\}"
    args = map(a -> brm_description_math(c,a), x.arguments)
    _brmd_applied_math(x.callable,args,x.keywords,c)
end

_brmd_coordinate_support(_f,coordinates) =
    _brmd_shared_bounds(coordinate.keywords for coordinate in coordinates)
function _brmd_coordinate_math(c,x,coordinates)
    support=_brmd_coordinate_support(x.callable,coordinates)
    parts=map(coordinates) do coordinate
        law=_brmd_distribution_math(c,coordinate)
        lower=get(coordinate.keywords,:lower,nothing); upper=get(coordinate.keywords,:upper,nothing)
        lower==get(support,:lower,nothing) && upper==get(support,:upper,nothing) && return law
        law*"\\ \\text{"*_brmd_text(c,:math_on)*"}\\ ["*(isnothing(lower) ? "-\\infty" : brm_description_math(c,lower))*","*
            (isnothing(upper) ? "\\infty" : brm_description_math(c,upper))*"]"
    end
    length(parts)==1 ? only(parts) : "\\left["*join(parts,";\\ ")*"\\right]"
end

_brmd_callable_name(f::Symbol) = f
_brmd_callable_name(f::Union{Function,Type}) = nameof(f)

_brmd_callable_name(f) = Symbol(nameof(typeof(f)))
# BRM's own prior markers read as the distributions they stand for.
_brmd_callable_name(::_BRMDFlatPrior) = :Flat
_brmd_callable_name(::_BRMDStandardNormalPrior) = :Normal

# A comparison is a predicate, and so are `|` and `&` joining one. As a value
# it is the indicator 1{P}: 1 when P holds and 0 otherwise, which is Julia's
# arithmetic on a Bool. A predicate nested in another is its bare proposition,
# so `(v == 2) | (v == 3)` reads 1{v = 2 ∨ v = 3}.
const _BRMD_COMPARISONS = ((==)=>"=",(!=)=>"\\ne",(<)=>"<",(<=)=>"\\le",(>)=>">",(>=)=>"\\ge")
_brmd_predicate(_x) = false
_brmd_predicate(x::BRMDescriptionComponent) = x.kind===:call && _brmd_predicate_call(x.callable,x)
_brmd_predicate_call(_f,_x) = false
_brmd_predicate_call(::Union{typeof(|),typeof(&)},x) = any(_brmd_predicate,x.arguments)
_brmd_proposition_math(c,x) = _brmd_predicate(x) ? _brmd_proposition_call_math(x.callable,c,x) :
    brm_description_math(c,x)
for (f,op) in _BRMD_COMPARISONS
    @eval _brmd_predicate_call(::$(typeof(f)),_x) = true
    @eval _brmd_proposition_call_math(::$(typeof(f)),c,x) =
        join((brm_description_math(c,a) for a in x.arguments),$(" "*op*" "))
end
for (f,op) in ((|)=>"\\lor",(&)=>"\\land")
    @eval _brmd_proposition_call_math(::$(typeof(f)),c,x) =
        join((_brmd_connective_operand_math(c,a) for a in x.arguments),$(" "*op*" "))
end
# A connective inside another is parenthesized; no precedence is implied.
_brmd_connective_operand_math(c,a) = _brmd_predicate(a) && a.callable in (|,&) ?
    "\\left("*_brmd_proposition_math(c,a)*"\\right)" : _brmd_proposition_math(c,a)
_brmd_call_math(f, args, kwargs, c) = _brmd_identifier(_brmd_callable_name(f)) *
    "\\left(" * join((args..., (_brmd_identifier(k) * "=" * brm_description_math(c,v)
         for (k,v) in _brmd_written_keywords(kwargs))...), ", ") * "\\right)"
# `broadcast=true` records a dotted call, `whole_array=true` one of the whole
# array and `entrywise=true` the product `.*` of two arrays; none is a keyword
# of the function.
_brmd_written_keywords(kwargs) =
    (k=>v for (k,v) in pairs(kwargs) if !(k in (:broadcast,:whole_array,:entrywise) && v===true))
# The built-in description of a function that reads a whole array (a total, a
# concatenation, a transpose) is not that of its dotted call, which applies it
# within each entry: `sum.(v)` is no total. Such a call stays a gap, written with
# its dot, until a hook describes it. A described function of an array belongs here.
_brmd_reads_array(_f) = false
_brmd_reads_array(::Union{typeof(sum),typeof(cumsum),typeof(maximum),typeof(minimum),
    typeof(vcat),typeof(adjoint),typeof(transpose),typeof(permutedims),typeof(reshape),
    typeof(eachrow),typeof(eachcol),typeof(range),typeof(getindex),Colon}) = true
_brmd_dotted_array_call(x) = x.kind===:call && get(x.keywords,:broadcast,false)===true &&
    _brmd_reads_array(x.callable)
# Julia's undotted `M ^ 2`, `exp(M)` and `A * B * C` of matrices are other values
# than the entrywise calls, which BRM writes `{M}^{2}` and `\exp(M)`. Each has a
# sentence of its own, and the power and the exponential a notation; a product
# is written as that of two matrices. SBBRMI emits no other whole-array call: a
# function added there without a fragment here is a gap named by the function.
_brmd_whole_array(kwargs) = get(kwargs,:whole_array,false)===true
_brmd_applied_math(f,args,kwargs,c) = _brmd_whole_array(kwargs) ?
    _brmd_whole_array_math(f,args,c) : _brmd_call_math(f,args,kwargs,c)
_brmd_whole_array_math(f,args,c) = _brmd_whole_array_math(_brmd_callable_name(f),args,c)
_brmd_whole_array_math(name::Symbol,args,c) = "\\operatorname{"*_brmd_escape(name)*"}_{\\mathrm{"*
    _brmd_text(c,:math_matrix)*"}}\\left("*join(args,", ")*"\\right)"
_brmd_whole_array_math(::typeof(^),args,c) = _brmd_whole_array_math(:pow,args,c)
_brmd_whole_array_math(::typeof(*),args,c) = _brmd_call_math(*,args,(;),c)
_brmd_whole_array_fragment(_f,_c) = nothing
for (f,text) in ((^)=>:matrix_power,exp=>:matrix_exponential,(*)=>:matrix_product)
    @eval _brmd_whole_array_fragment(::$(typeof(f)),c) =
        BRMDescriptionFragment(prose=(_brmd_text(c,$(QuoteNode(text))),),covers=(c.id,))
end
_brmd_call_name(x) = _brmd_dotted_array_call(x) ? Symbol(_brmd_callable_name(x.callable),:.) :
    _brmd_callable_name(x.callable)
_brmd_call_math(::typeof(+), args, _kwargs, _c) = "\\left(" * join(args," + ") * "\\right)"
_brmd_call_math(::typeof(-), args, _kwargs, _c) = "\\left(" *
    (length(args)==1 ? "-" * only(args) : join(args," - ")) * "\\right)"
# `M .* B` of two arrays is written with ⊙, every other product with a dot. A
# sum over a plate's rows names each entry, `Σ_j a_j · b_j`: those are numbers.
_brmd_call_math(::typeof(*), args, kwargs, c) = "\\left(" *
    join(args, get(kwargs,:entrywise,false)===true && !haskey(c.provenance,:plate_rows) ?
        " \\odot " : " \\cdot ") * "\\right)"
# The products `*` and `.*` are resolved to once their operands' shapes are
# read (preparation_shapes.jl): Julia's product, of entries or of a matrix and
# a vector.
for f in (_brm_julia_product, _brm_dotted_product, _brm_matvec, _brm_broadcast_matvec)
    @eval _brmd_call_math(::$(typeof(f)), args, kwargs, c) = _brmd_call_math(*, args, kwargs, c)
    @eval _brmd_builtin_call(::$(typeof(f)), c) = BRMDescriptionFragment(covers=(c.id,))
end
_brmd_call_math(::typeof(/), args, _kwargs, _c) = length(args)==2 ?
    "\\frac{" * args[1] * "}{" * args[2] * "}" : join(args,"/")
_brmd_call_math(::typeof(^), args, _kwargs, _c) = "{" * args[1] * "}^{" * args[2] * "}"
_brmd_call_math(::typeof(getindex), args, _kwargs, _c) =
    "{" * args[1] * "}_{" * join(args[2:end], ",") * "}"
_brmd_call_math(::typeof(exp), args, _kwargs, _c) = "\\exp\\left(" * only(args) * "\\right)"
_brmd_call_math(::typeof(log), args, _kwargs, _c) = "\\log\\left(" * only(args) * "\\right)"
_brmd_call_math(::typeof(sqrt), args, _kwargs, _c) = "\\sqrt{" * only(args) * "}"
_brmd_call_math(::typeof(logistic), args, _kwargs, _c) = "\\operatorname{logit}^{-1}\\left(" * only(args) * "\\right)"
# The log-odds log(p/(1-p)), the inverse of the logistic sigmoid above.
_brmd_call_math(::typeof(logit), args, _kwargs, _c) = "\\operatorname{logit}\\left(" * only(args) * "\\right)"

# log1p(x) = log(1 + x), expm1(x) = exp(x) - 1: standard functions with their
# standard names, elementwise when broadcast.
_brmd_call_math(::typeof(log1p),args,_kwargs,_c) = "\\operatorname{log1p}\\left("*only(args)*"\\right)"
_brmd_call_math(::typeof(expm1),args,_kwargs,_c) = "\\operatorname{expm1}\\left("*only(args)*"\\right)"
for f in (log1p,expm1)
    @eval _brmd_builtin_call(::$(typeof(f)),c)=BRMDescriptionFragment(covers=(c.id,))
end

# Distribution equations use explicit parameter conventions. A normal's second
# constructor argument is an SD; the conventional Gaussian equation uses variance.
_brmd_law(_f) = nothing
_brmd_law(::_BRMDFlatPrior) = :improper_flat
_brmd_law(::_BRMDStandardNormalPrior) = :standard_normal
_brmd_law(::Type{<:Flat}) = :improper_flat
_brmd_law(::Type{<:Normal}) = :normal_sd
_brmd_law(::Type{<:Exponential}) = :exponential_scale
_brmd_law(::Type{<:LogNormal}) = :lognormal_sd
_brmd_law(::Type{<:Gamma}) = :gamma_scale
_brmd_law(::Type{<:Beta}) = :beta
_brmd_law(::Type{<:Cauchy}) = :cauchy
_brmd_law(::Type{<:TDist}) = :student_t_standard
_brmd_law(::Type{<:LocationScale}) = :affine
_brmd_law(::Type{<:InverseGamma}) = :inverse_gamma
_brmd_law(::Type{<:Bernoulli}) = :bernoulli
_brmd_law(::Type{<:BernoulliLogit}) = :bernoulli_logit
_brmd_law(::Type{<:Binomial}) = :binomial
_brmd_law(::Type{<:BinomialLogit}) = :binomial_logit
_brmd_law(::Type{<:BetaBinomial2}) = :beta_binomial_mean_precision
_brmd_law(::Type{<:Poisson}) = :poisson
# `Categorical` is Distributions' `DiscreteNonParametric` over `1:K`; name it as written.
_brmd_law(::Type{<:Categorical}) = :categorical
_brmd_law(::Type{<:NegativeBinomial}) = :negative_binomial
_brmd_law(::Type{<:NegativeBinomial2}) = :negative_binomial_mean
# A known value (`sd(...) = v`, `cor(:, ID) = R`) is the point mass at it.
_brmd_law(::Type{<:Dirac}) = :point_mass
_brmd_law(::Type{<:Dirichlet}) = :dirichlet
_brmd_law(::Type{<:LKJCholesky}) = :lkj
_brmd_law(::Type{<:Weibull}) = :weibull
_brmd_law(::Type{<:Uniform}) = :uniform
_brmd_law(::typeof(MvNormalCholesky)) = :mvnormal_cholesky

_brmd_law(::typeof(brm_total)) = :exact_total
_brmd_law(::typeof(brm_icar)) = :icar
_brmd_law(::typeof(brm_gmrf)) = :gmrf
_brmd_law(::typeof(brm_gmrf_vecchia)) = :gmrf_vecchia
_brmd_law(::typeof(brm_gmrf_multiresolution)) = :gmrf_multiresolution

_brmd_law_math(_c,::Val{:normal_sd},a) = "\\mathcal N\\left(" *
    (isempty(a) ? "0,1" : first(a)*","*(length(a)<2 ? "1" : "{"*a[2]*"}^{2}")) * "\\right)"
_brmd_law_math(_c,::Val{:standard_normal},_a) = "\\mathcal N(0,1)"
_brmd_law_math(c,::Val{:improper_flat},_a) = "\\operatorname{Flat}_{\\mathrm{"*_brmd_text(c,:math_improper)*"}}"
_brmd_law_math(c,::Val{:allocation_only},_a) = "1\\quad\\text{"*_brmd_text(c,:math_no_density)*"}"
_brmd_law_math(c,::Val{:exponential_scale},a) = "\\operatorname{Exponential}_{\\mathrm{"*_brmd_text(c,:math_scale)*"}}(" *
    (isempty(a) ? "1" : only(a)) * ")"
_brmd_law_math(c,::Val{:exponential_rate},a) = "\\operatorname{Exponential}_{\\mathrm{"*_brmd_text(c,:math_rate)*"}}(" * only(a) * ")"
_brmd_law_math(c,::Val{:gamma_scale},a) = "\\operatorname{Gamma}_{\\mathrm{"*_brmd_text(c,:math_shape_scale)*"}}(" * join(a,",") * ")"
_brmd_law_math(c,::Val{:gamma_rate},a) = "\\operatorname{Gamma}_{\\mathrm{"*_brmd_text(c,:math_shape_rate)*"}}(" * join(a,",") * ")"
_brmd_law_math(c,::Val{:lognormal_sd},a) = "\\operatorname{LogNormal}_{\\mathrm{"*_brmd_text(c,:math_log_sd)*"}}(" * join(a,",") * ")"
_brmd_law_math(_c,::Val{:bernoulli_logit},a) = "\\operatorname{Bernoulli}(\\operatorname{logit}^{-1}(" * only(a) * "))"
_brmd_law_math(_c,::Val{:binomial_logit},a) = "\\operatorname{Binomial}(" * a[1] * ",\\operatorname{logit}^{-1}(" * a[2] * "))"
_brmd_law_math(c,::Val{:beta_binomial_mean_precision},a) = "\\operatorname{BetaBinomial}_{\\mathrm{" *
    _brmd_text(c,:math_trials_mean_precision) * "}}(" * join(a,",") * ")"
_brmd_law_math(_c,::Val{:lkj},a) = "\\operatorname{LKJCholesky}(" * join(a,",") * ")"
_brmd_law_math(c,::Val{:negative_binomial_mean},a) = "\\operatorname{NegBinomial}_{\\mathrm{"*
    _brmd_text(c,:math_mean_dispersion)*"}}(" * join(a,",") * ")"
_brmd_law_math(_c,::Val{:point_mass},a) = "\\operatorname{Dirac}\\left(" * only(a) * "\\right)"
# `brm_icar(node1, node2, comp_start, comp_size)`: the edge lists and component
# segments are data, named rather than spelled out.
_brmd_law_math(c,::Val{:icar},_a) = "\\operatorname{ICAR}(\\text{"*_brmd_text(c,:math_icar_edges)*
    "};\\ \\text{"*_brmd_text(c,:math_icar_sum_to_zero)*"})"
_brmd_law_math(_c,::Val{:categorical},a) = "\\operatorname{Categorical}(" * join(a,",") * ")"
_brmd_law_math(_c,::Val{:uniform},a) = "\\operatorname{Uniform}(" * (isempty(a) ? "0,1" : join(a,",")) * ")"
_brmd_law_math(_c,::Val{:student_t_standard},a) = "t_{"*only(a)*"}(0,1)"
_brmd_law_math(_c,::Val{:student_t_location_scale},a) = "t_{"*a[1]*"}("*join(a[2:3],",")*")"
_brmd_law_math(_c,::Val{:mvnormal_cholesky},a) = "\\mathcal N(" * a[1] * "," * a[2] * a[2] * "^{\\mathsf T})"
_brmd_law_math(_c,::Val{:gmrf},_a) = "\\mathcal N(0,(Q_t\\otimes\\Omega^{-1}\\otimes Q_s)^{-1})"
_brmd_law_math(_c,::Val{:gmrf_vecchia},_a) = "\\mathcal N(0,\\Omega\\otimes[(I-B)^{\\mathsf T}F^{-1}(I-B)]^{-1})"
# The absorbed coefficients' prior p(beta) is integrated out exactly. With
# group-level predictors each group's mean uses its own column values w_i.
_brmd_exact_total_math(sds,group_level::Bool=false) = "\\int\\prod_{i}\\mathcal N\\left(\\mathbf t_{i}\\mid "*
    (group_level ? "A(\\mathbf w_{i}\\circ\\boldsymbol\\beta)" : "A\\boldsymbol\\beta")*",\\operatorname{diag}\\left("*
    sds*"\\right)^{2}\\right)\\,p(\\boldsymbol\\beta)\\,d\\boldsymbol\\beta"
_brmd_law_math(_c,::Val{:exact_total},a) = _brmd_exact_total_math(a[1])
_brmd_law_math(_c,::Val{L},a) where L = "\\operatorname{" * _brmd_escape(L) * "}(" * join(a,",") * ")"
_brmd_law_prose(c,::Val{:normal_sd}) = _brmd_text(c,:law_normal_sd)
_brmd_law_prose(c,::Val{:standard_normal}) = _brmd_text(c,:law_standard_normal)
_brmd_law_prose(c,::Val{:icar}) = _brmd_text(c,:law_icar)
_brmd_law_prose(c,::Val{:gmrf}) = _brmd_text(c,:law_gmrf)
_brmd_law_prose(c,::Val{:gmrf_vecchia}) = _brmd_text(c,:law_gmrf_vecchia)
_brmd_law_prose(c,::Val{:gmrf_multiresolution}) = _brmd_text(c,:law_gmrf_multiresolution)
_brmd_law_math(_c,::Val{:gmrf_multiresolution},_a) = "z_k(t)\\sim\\mathrm{OU}(0,\\Omega,\\ell_t)"
_brmd_law_prose(c,::Val{:improper_flat}) = _brmd_text(c,:law_improper_flat)
_brmd_law_prose(c,::Val{:allocation_only}) = _brmd_text(c,:law_allocation_only)
_brmd_law_prose(c,::Val{:exponential_rate}) = _brmd_text(c,:law_exponential_rate)
_brmd_law_prose(c,::Val{:exponential_scale}) = _brmd_text(c,:law_exponential_scale)
_brmd_law_prose(c,::Val{:gamma_rate}) = _brmd_text(c,:law_gamma_rate)
_brmd_law_prose(c,::Val{:gamma_scale}) = _brmd_text(c,:law_gamma_scale)
_brmd_law_prose(c,::Val{:lognormal_sd}) = _brmd_text(c,:law_lognormal_sd)
_brmd_law_prose(c,::Val{:student_t_standard}) = _brmd_text(c,:law_student_t_standard)
_brmd_law_prose(c,::Val{:student_t_location_scale}) = _brmd_text(c,:law_student_t_location_scale)
_brmd_law_prose(c,::Val{:affine}) = _brmd_text(c,:law_affine)
_brmd_law_prose(c,::Val{:mvnormal_cholesky}) = _brmd_text(c,:law_mvnormal_cholesky)
_brmd_law_prose(c,::Val{:exact_total}) = _brmd_text(c,:law_exact_total)
_brmd_law_prose(c,::Val{:negative_binomial_mean}) = _brmd_text(c,:law_negative_binomial_mean)
_brmd_law_prose(c,::Val{:beta_binomial_mean_precision}) = _brmd_text(c,:law_beta_binomial_mean_precision)
_brmd_law_prose(c,::Val{L}) where L = _brmd_text(c,:law_declared;law=L)

# Children `(id..., :coordinate, i)` of a BRM-generated vector prior.
_brmd_coordinates(x::BRMDescriptionComponent) = Tuple(child for child in x.children
    if length(child.id)==length(x.id)+2 && child.id[1:length(x.id)]==x.id && child.id[end-1]===:coordinate)

# A coordinatewise law prints its children. Abbreviating the raw arguments
# would emit definitions that the displayed equation never uses.
_brmd_has_coordinates(x) = x isa BRMDescriptionComponent && !isempty(_brmd_coordinates(x))

function _brmd_distribution_math(c,x::BRMDescriptionComponent)
    coordinates=_brmd_coordinates(x)
    isempty(coordinates) || return _brmd_coordinate_math(c,x,coordinates)
    law = _brmd_law(x.callable)
    isnothing(law) && return brm_description_math(c,x)
    law===:affine && return "\\operatorname{LocationScale}("*
        brm_description_math(c,x.arguments[1])*","*brm_description_math(c,x.arguments[2])*","*
        _brmd_distribution_math(c,x.arguments[3])*")"
    law===:exact_total && return _brmd_exact_total_math(
        brm_description_math(c,x.arguments[1]),haskey(x.keywords,:group_columns))
    law===:point_mass && return _brmd_law_math(c,Val(law),(_brmd_point_mass_math(c,only(x.arguments)),))
    _brmd_law_math(c,Val(law),map(a -> brm_description_math(c,a),x.arguments))
end
_brmd_distribution_math(c,x) = brm_description_math(c,x)

_brmd_covariate_math(c,x) = brm_description_math(c,x)
_brmd_covariate_math(c,x::NamedTuple)=haskey(x,:callable) ?
    _brmd_transformed_math(x.callable,c,x) : brm_description_math(c,x)
function _brmd_covariate_math(c,x::BRMDescriptionComponent)
    _brmd_transformed_math(x.callable,c,x)
end
_brmd_transformed_math(_f,c,x) = brm_description_math(c,x)
function _brmd_transform_constant(c,x,kind)
    source = isempty(x.arguments) ? nothing : first(x.arguments)
    source isa BRMDescriptionReference || return nothing
    entries = filter(e -> e.kind in (kind,Symbol(:missing_,kind)) && e.source isa BRMDescriptionReference &&
                           e.source.name === source.name,c.fitted_constants)
    length(entries)==1 || return nothing
    entry=only(entries)
    entry.kind===kind && return entry.value
    fit=entry.value.fit
    kind===:center ? fit.mean : (fit.mean,fit.scale)
end
function _brmd_transformed_math(::typeof(center),c,x)
    anchor=_brmd_transform_constant(c,x,:center)
    isnothing(anchor) && return brm_description_math(c,x)
    "(" * brm_description_math(c,only(x.arguments)) * "-" * _brmd_number(c,anchor) * ")"
end
function _brmd_scale_math(c,x,kind)
    anchor=_brmd_transform_constant(c,x,kind)
    isnothing(anchor) && return brm_description_math(c,x)
    fitted = anchor isa NamedTuple ? Tuple(values(anchor)) : anchor
    fitted isa Tuple && length(fitted)==2 || return brm_description_math(c,x)
    "\\frac{" * brm_description_math(c,only(x.arguments)) * "-" * _brmd_number(c,fitted[1]) * "}{" * _brmd_number(c,fitted[2]) * "}"
end
_brmd_transformed_math(::typeof(zscale),c,x) = _brmd_scale_math(c,x,:zscale)
_brmd_transformed_math(::typeof(standardize),c,x) = _brmd_scale_math(c,x,:standardize)

const _BRMD_SUM_WIDTH = 160
_brmd_beta(c,label; index="") =
    "\\beta_{" * _brmd_escape(c.provenance.owner) * "," * _brmd_escape(label) * index * "}"

# Separate Markdown code spans keep punctuation literal and let the list wrap.
function _brmd_level_markdown(level)
    s=string(level)
    isempty(s) && return "`\"\"`"
    occursin('`',s) || return "`"*s*"`"
    fence=repeat("`",1+maximum(length(m.match) for m in eachmatch(r"`+",s)))
    fence*" "*s*" "*fence
end

# A factor is one addend. Keep the sum's domain beside the equation, in the
# fitted order of the coefficients, even when the reference was moved.
function _brmd_factor_math(c,name,prose; ref=nothing)
    ps=BRMPriorDescription[p for p in c.priors if first(_brmd_local_id(p))===:population &&
        _brmd_local_id(p)[2]===c.provenance.owner && get(p.source,:predictor,nothing)===name]
    isempty(ps) && return nothing
    # Two terms may use the same column at different references. Their fitted
    # block names distinguish the coefficients, but both indicators read name.
    block(p)=_brmd_local_id(p)[3]
    label=name
    columns=c.provenance.design_columns
    in_design=!isnothing(columns) && any(col -> _brmd_design_factor(col) && col.source===name,columns)
    # A bare string term may already be in the design while a releveled
    # factor on that same column has its own block of priors.
    in_design && isnothing(ref) && return nothing
    if in_design || !allequal(block(p) for p in ps)
        if !isnothing(ref)
            # Cell means keep the requested level first and omit no level.
            i=findfirst(p -> last(_brmd_local_id(p))==1 &&
                something(p.source.reference,p.source.level)==ref,ps)
            isnothing(i) && return nothing
            label=block(ps[i])
        end
        filter!(p -> block(p)===label,ps)
        isempty(ps) && return nothing
    end
    expanded=String[]
    width=0
    for p in ps
        level=string(p.source.level)
        piece=_brmd_factor_indicator(c,name,label,_brmd_escape(level),brm_description_math(c,level))
        width+=length(piece)+(isempty(expanded) ? 0 : length(" + "))
        width>_BRMD_SUM_WIDTH && break
        push!(expanded,piece)
    end
    width<=_BRMD_SUM_WIDTH && return join(expanded," + ")

    _brmd_factor_sum(c,name,label,(p.source.level for p in ps),first(ps).source.reference,prose)
end
_brmd_factor_indicator(c,name,label,index,value) =
    _brmd_beta(c,label;index="="*index)*"\\,\\mathbf 1\\{"*brm_description_symbol(c,name)*"="*value*"\\}"
function _brmd_factor_sum(c,name,label,values,reference,prose)
    levels=join((_brmd_level_markdown(v) for v in values),", ")
    push!(prose,isnothing(reference) ?
        _brmd_text(c,:factor_levels;name=label,levels) :
        _brmd_text(c,:factor_levels_reference;name=label,levels,reference=_brmd_level_markdown(reference)))
    "\\sum_{\\ell}"*_brmd_factor_indicator(c,name,label,"\\ell","\\ell")
end
_brmd_term_math(c,x::Integer,prose) = x==1 ? _brmd_beta(c,:Intercept) : string(x)
_brmd_term_math(c,x::Number,prose) = _brmd_number(c,x)
_brmd_term_math(c,x::BRMDescriptionReference,prose) = something(_brmd_factor_math(c,x.name,prose),
    _brmd_beta(c,x.name)*"\\,"*brm_description_math(c,x))
_brmd_term_math(c,x,prose) = brm_description_math(c,x)
_brmd_term_math(c,x::BRMDescriptionComponent,prose) = _brmd_term_call_math(x.callable,c,x,prose)
# A direct term (`_sb_is_direct_term`) enters the predictor without a coefficient.
_brmd_term_call_math(f,c,x,prose) = _sb_is_direct_term(f) ? brm_description_math(c,x) :
    _brmd_beta(c,_brmd_callable_name(x.callable))*"\\,"*_brmd_covariate_math(c,x)
_brmd_term_call_math(::typeof(+),c,x,prose) = join((_brmd_term_math(c,a,prose) for a in x.arguments)," + ")
_brmd_term_call_math(::typeof(-),c,x,prose) = join((_brmd_term_math(c,a,prose) for a in x.arguments)," - ")
_brmd_term_call_math(::typeof(offset),c,x,prose) = _brmd_covariate_math(c,only(x.arguments))
_brmd_term_call_math(::typeof(&),c,x,prose) = _brmd_beta(c,:interaction)*"\\," *
    join((_brmd_covariate_math(c,a) for a in x.arguments),"\\,")
function _brmd_term_call_math(::typeof(factor),c,x,prose)
    a=only(x.arguments)
    a isa BRMDescriptionReference || return brm_description_math(c,x)
    something(_brmd_factor_math(c,a.name,prose;ref=get(x.keywords,:ref,nothing)),"0")
end
for f in (me,mi,mo,ar,interval_censored)
    @eval _brmd_term_call_math(::$(typeof(f)),c,x,prose) = brm_description_math(c,x)
end
_brmd_term_call_math(::typeof(kernel),c,x,prose) = _brmd_kernel_math(c,x)
function _brmd_kernel_math(c,x)
    "\\mathcal K_{"*_brmd_escape(x.provenance.owner)*",g_j}"
end
function _brmd_group_term_math(c,x)
    effects=first(x.arguments)
    group=last(x.arguments)
    membership=group isa BRMDescriptionComponent && group.callable===mm
    group isa BRMDescriptionComponent && group.callable===gr && (group=first(group.arguments))
    group_name=membership ? Tuple(a.name for a in group.arguments) : group isa BRMDescriptionReference ? group.name : :group
    shared=length(x.arguments)==3 ? x.arguments[2] : nothing
    shared_id=shared isa BRMDescriptionReference ? shared.name : shared
    blocks=filter(g->g.group==group_name && g.shared_id==shared_id &&
        any(m->m.predictor===c.provenance.owner,g.margins),c.provenance.random_effects)
    isempty(blocks) && return "\\mathbf z_{"*_brmd_escape(c.provenance.owner)*","*_brmd_escape(group_name)*",j}^{\\mathsf T}\\mathbf b_{"*
        _brmd_escape(c.provenance.owner)*","*_brmd_escape(group_name)*",g_j}"
    join(((membership ? "\\sum_m\\widetilde w_{jm}\\," : "")*
        "\\mathbf z_{"*_brmd_escape(c.provenance.owner)*","*_brmd_block_math(c,g.id)*",j}^{\\mathsf T}\\mathbf b_{"*
        _brmd_block_math(c,g.id)*(membership ? ",g_{jm}}" : ",g_j}") for g in blocks)," + ")
end
_brmd_term_call_math(::typeof(|),c,x,prose) = _brmd_group_term_math(c,x)
_brmd_term_call_math(::typeof(doublepipe),c,x,prose) = _brmd_group_term_math(c,x)

# Built-in semantic coverage is explicit. Unknown callable identities stay gaps.
_brmd_builtin_call(_f,c) = begin
    law=_brmd_law(c.callable)
    isnothing(law) ? nothing : isempty(_brmd_coordinates(c)) ?
        BRMDescriptionFragment(covers=(c.id,)) : _brmd_coordinatewise_fragment(c)
end
_brmd_coordinatewise_fragment(c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:coordinatewise_prior),),
    covers=(c.id,))
for f in (+,-,*,/,^,exp,log,sqrt,logistic,logit,log1pexp,abs,sum,cumsum,maximum,minimum,
          getindex,getproperty,identity,|,doublepipe,&,gr,offset,protect,factor,ragged,
          center,zscale,standardize,==,!=,<,<=,>,>=)
    @eval _brmd_builtin_call(::$(typeof(f)),c) = BRMDescriptionFragment(covers=(c.id,))
end

# The coordinates of a cell latent through a bijection (cell_total_coordinates.jl):
# their density is the cell's law, described with the cell's statements.
_brmd_builtin_call(::typeof(brm_shares),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:cell_shares_coordinates),),covers=(c.id,))
_brmd_builtin_call(::typeof(brm_cell_dirichlet),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:cell_simplex_coordinates),),covers=(c.id,))
_brmd_builtin_call(::typeof(brm_cell_stick_dirichlet),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:cell_stick_simplex_coordinates),),covers=(c.id,))
# `x[1:n] .~ Family.(...)` (`_brm_vector_prior(n, law)`): one element law,
# itself a described component, shared by every coordinate.
_brmd_builtin_call(::typeof(_brm_vector_prior),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:vector_prior),),covers=(c.id,))
# `family_by(code, D1, …)` (family_by.jl): each listed law is itself a
# described component; the code chooses among them.
_brmd_builtin_call(::typeof(family_by),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:family_by),),covers=(c.id,))
# A declared matrix (`W[1:m, 1:n] .~ ...`, `eachrow(G[1:m, 1:n]) .~ ...`):
# one element or slice law, itself a described component, shared by every
# entry, row or column.
_brmd_builtin_call(::typeof(_brm_matrix_prior),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:matrix_prior),),covers=(c.id,))
_brmd_builtin_call(::typeof(_brm_matrix_rows_prior),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:matrix_rows_prior),),covers=(c.id,))
_brmd_builtin_call(::typeof(_brm_matrix_cols_prior),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:matrix_cols_prior),),covers=(c.id,))
for f in (eachrow,eachcol)
    @eval _brmd_builtin_call(::$(typeof(f)),c)=BRMDescriptionFragment(
        prose=(_brmd_text(c,:matrix_slices),),covers=(c.id,))
end
_brmd_builtin_call(::typeof(permutedims),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:transposition),),covers=(c.id,))
_brmd_call_math(::typeof(permutedims),args,_kwargs,_c) =
    "\\left("*only(args)*"\\right)^{\\mathsf T}"
_brmd_builtin_call(::Type{<:Ref},c)=BRMDescriptionFragment(covers=(c.id,))
# `HiddenMarkov(initial, transition, emissions)`: the forward algorithm over
# the state paths (hidden_markov.jl).
_brmd_builtin_call(::Type{<:HiddenMarkov},c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,get(c.keywords,:log_weights,false) === true ?
        :hidden_markov_log_weights : :hidden_markov),),covers=(c.id,))
# `vcat` is SLIC's block-wise prior family, decomposing the same way, or,
# outside distribution position, value concatenation (`_brmd_distribution`).
_brmd_builtin_call(::typeof(vcat),c)=!isempty(_brmd_coordinates(c)) ? _brmd_coordinatewise_fragment(c) :
    get(c.provenance,:concatenation,false) ? BRMDescriptionFragment(
        prose=(_brmd_text(c,:concatenation),),
        covers=(c.id,)) : nothing
function _brmd_builtin_call(::typeof(mm),c)
    weights=c.keywords.weights
    # A member whose label is missing is absent and weighs 0 (`_brm_prepare_mm`).
    # Omitted weights are equal: the `M_j` present members share a normalized
    # row, and keep `1/M` without normalization, so such a row sums to one only
    # when every member is present.
    normalized=c.keywords.normalize
    shared=isnothing(weights) && normalized
    n=length(c.arguments)
    definition=shared ? "\\widetilde w_{jm}=1/M_j" :
        isnothing(weights) ? "\\widetilde w_{jm}=1/"*string(n) :
        normalized ? "\\widetilde w_{jm}=w_{jm}/\\sum_h w_{jh}" : "\\widetilde w_{jm}=w_{jm}"
    prose=join((_brmd_text(c,:multi_membership;groups=join((_brmd_path_markdown(a.name) for a in c.arguments),", ")),
        _brmd_text(c,normalized ? :multi_membership_normalized : :multi_membership_unscaled),
        _brmd_text(c,:multi_membership_weights;weights=isnothing(weights) ? _brmd_text(c,:equal_weights) :
            "\$"*brm_description_math(c,weights)*"\$"),
        _brmd_text(c,:multi_membership_absent),
        (shared ? (_brmd_text(c,:multi_membership_present),) : ())...)," ")
    BRMDescriptionFragment(prose=(prose,),
        equations=(definition,),covers=(c.id,))
end
function _brmd_builtin_call(::Type{<:LocationScale},c)
    location,scale,base=c.arguments
    loc=brm_description_math(c,location); s=brm_description_math(c,scale)
    prose=_brmd_text(c,:affine_density)
    base isa BRMDescriptionComponent && _brmd_law(base.callable)===:student_t_standard &&
        (prose*=" "*_brmd_text(c,:affine_student_t))
    BRMDescriptionFragment(prose=(prose,),equations=("Z\\sim{}"*_brmd_distribution_math(c,base),
        "p_Y(y)=\\frac{1}{"*s*"}f_Z\\left(\\frac{y-"*loc*"}{"*s*"}\\right)"),covers=(c.id,))
end
# A bound as a value where its spelling states one: an authored law carries
# `nothing` and `Inf` as names, and `-Inf` as a call.
_brmd_bound_value(x) = x
_brmd_bound_value(x::BRMDescriptionReference) = x.name===:nothing ? nothing : x.name===:Inf ? Inf : x
function _brmd_bound_value(x::BRMDescriptionComponent)
    x.callable===(-) && length(x.arguments)==1 || return x
    value=_brmd_bound_value(only(x.arguments))
    value isa Real && isinf(value) ? -value : x
end
# A bound is a keyword or, when `position` is an index, that positional argument.
_brmd_bound(c,key,position) = _brmd_bound_value(haskey(c.keywords,key) ? c.keywords[key] :
    !isnothing(position) && length(c.arguments)>=position ? c.arguments[position] : nothing)
function _brmd_bound_math(c,value,fallback)
    value isa Real && isinf(value) && return value<0 ? "-\\infty" : "\\infty"
    value===nothing ? fallback : brm_description_math(c,value)
end
# The bounds of a `truncated` or `censored` call, or `nothing` where they are not
# read: the call then stays a coverage gap and is never described as unbounded.
# They are the keywords `lower=` and `upper=`, or the arguments after the base
# law, as in `censored.(Normal.(mu, s), lo, nothing)`. StanBlocks' combinators
# take keywords only, but a `@plate` cell on either backend takes both spellings
# (`_brm_cell_bound_arguments`). After a family token, as in
# `censored(normal, mu, s; lower=lo)`, every argument belongs to the family.
function _brmd_bounds(c)
    token=!isempty(c.arguments) && _brmd_callable(first(c.arguments))
    named=haskey(c.keywords,:lower) || haskey(c.keywords,:upper)
    # Without the internal keywords of a latent through a bijection.
    n=length(last(_brmd_cell_bijection(c)).arguments)
    (token ? named : named ? n==1 : n in 2:3) || return nothing
    lower,upper=named ? (nothing,nothing) : (2,3)
    (; lower=_brmd_bound(c,:lower,lower),upper=_brmd_bound(c,:upper,upper))
end
function _brmd_bounds_math(c)
    bounds=_brmd_bounds(c)
    isnothing(bounds) ? nothing : (_brmd_bound_math(c,bounds.lower,"-\\infty"),
        _brmd_bound_math(c,bounds.upper,"\\infty"))
end
_brmd_builtin_call(::typeof(truncated),c) = _brmd_truncation_fragment(c)

function _brmd_truncation_fragment(c)
    bounds=_brmd_bounds_math(c)
    isnothing(bounds) && return nothing
    lower,upper=bounds
    BRMDescriptionFragment(prose=(_brmd_text(c,:truncation),),
        equations=("p(y)=\\frac{f(y)\\,\\mathbf1\\{"*lower*"\\le y\\le "*upper*"\\}}{F("*upper*")-F("*lower*"^-)}",),covers=(c.id,))
end
_brmd_builtin_call(::typeof(censored),c) = _brmd_censoring_fragment(c)

function _brmd_censoring_fragment(c)
    bounds=_brmd_bounds_math(c)
    isnothing(bounds) && return nothing
    lower,upper=bounds
    rows=String[]
    lower!="-\\infty" && push!(rows,"F("*lower*")&y="*lower)
    condition=(lower=="-\\infty" ? "y" : lower*"<y")*(upper=="\\infty" ? "" : "<"*upper)
    lower=="-\\infty" && upper=="\\infty" && (condition="y\\in\\mathbb R")
    push!(rows,"f(y)&"*condition)
    upper!="\\infty" && push!(rows,"1-F("*upper*"^-)&y="*upper)
    BRMDescriptionFragment(prose=(_brmd_text(c,:censoring),),
        equations=("p(y)=\\begin{cases}"*join(rows,"\\\\")*"\\end{cases}",),covers=(c.id,))
end
function _brmd_builtin_call(::typeof(interval_censored),c)
    base=first(c.arguments)
    if base isa BRMDescriptionReference
        return BRMDescriptionFragment(prose=(_brmd_text(c,:interval_censored_predictor),),covers=(c.id,))
    end
    upper=_brmd_bound_math(c,_brmd_bound(c,:upper,2),"U_j")
    BRMDescriptionFragment(prose=(_brmd_text(c,:interval_censored_response),),
        equations=("\\mathcal L_j=F("*upper*")-F(L_j)\\quad\\text{"*_brmd_text(c,:math_continuous)*"}",
            "\\mathcal L_j=F("*upper*")-F(L_j-1)\\quad\\text{"*_brmd_text(c,:math_integer)*"}"),covers=(c.id,))
end
function _brmd_builtin_call(::typeof(weighted),c)
    weight=c.arguments[2]
    w=weight isa BRMDescriptionComponent && !isempty(weight.arguments) ?
        brm_description_math(c,first(weight.arguments)) : brm_description_math(c,weight)
    if weight isa BRMDescriptionComponent && weight.callable===aweights
        base=first(c.arguments)
        base isa BRMDescriptionComponent && _brmd_law(base.callable)===:normal_sd || return nothing
        a=map(x->brm_description_math(c,x),base.arguments)
        mean=isempty(a) ? "0" : first(a)
        sd=length(a)<2 ? "1" : a[2]
        output=brm_description_math(c,BRMDescriptionReference(c.provenance.owner,:observation))
        return BRMDescriptionFragment(prose=(_brmd_text(c,:analytic_weights),),
            equations=(output*"\\sim\\mathcal N("*mean*",{"*sd*"}^{2}/"*w*")",),covers=(c.id,))
    end
    _brmd_weight_fragment(c,w)
end
_brmd_weight_fragment(c,w) = BRMDescriptionFragment(prose=(_brmd_text(c,:observation_weights),),
    equations=("\\log\\mathcal L=\\sum_j "*w*"\\log p(y_j\\mid\\theta)",),covers=(c.id,))

for f in (aweights,fweights,weights)
    @eval _brmd_builtin_call(::$(typeof(f)),c)=BRMDescriptionFragment(covers=(c.id,))
end

# The value a kernel cell collects, or `nothing` when it collects none: a cell
# that only observes ends in `nothing`, and a trailing loop or block is no value.
function _brmd_kernel_final(c)
    body=last(first(c.arguments).arguments)
    final=body isa BRMDescriptionComponent && body.callable===:block && !isempty(body.arguments) ? last(body.arguments) : body
    isnothing(final) || final isa BRMDescriptionReference && final.name===:nothing && final.axis===:local ||
        final isa BRMDescriptionComponent && final.kind===:syntax && final.callable in (:if,:for,:while,:block) ?
        nothing : final
end
function _brmd_builtin_call(::typeof(kernel),c)
    plate=_brmd_cell_plate(c)
    isnothing(plate) || return _brmd_plate_fragment(c,plate)
    aliases=filter(b->b.role===:alias,c.bindings)
    definitions=String[]; notes=NamedTuple[]; counter=Ref(0)
    binding_prose=String[]
    # A binding's value reads the enclosing model, never the cell's own names:
    # `log_a` in `ragged(log_a, g, labels)` is the model's `log_a`.
    outer=BRMDescriptionComponent(c.id,c.kind,c.callable,c.arguments,c.keywords,c.axes,
        c.outputs,c.priors,c.fitted_constants,c.children,c.provenance,c.notation,
        Tuple(b for b in c.bindings if b.role!==:alias))
    for (index,b) in enumerate(aliases)
        symbol="a_{"*string(c.provenance.description_number)*","*string(index)*"}"
        push!(notes,(;name=(:kernel_binding,c.id,b.name),symbol,
            meaning=_brmd_text(c,:kernel_input_meaning;name=b.name,owner=c.provenance.owner),
            part_of=c.provenance.owner))
        value=_brmd_compact_expression(outer,b.value,definitions,notes,counter;root=true)
        localcontext=_brmd_render_context(outer;notation=(c.notation...,notes...))
        push!(definitions,_brmd_assignment_equation(localcontext,symbol,value))
        push!(binding_prose,_brmd_text(c,:kernel_input;name=b.name,symbol))
    end
    final=_brmd_kernel_final(c)
    equations=isnothing(final) ? () : (_brmd_assignment_equation(c,_brmd_kernel_math(c,c),final),)
    BRMDescriptionFragment(prose=(_brmd_text(c,:kernel_mapping;owner=c.provenance.owner),binding_prose...),
        equations=(equations...,definitions...),notation=Tuple(notes),covers=(c.id,))
end

function _brmd_call_math(::typeof(addprop),args,_kwargs,_c)
    "\\sqrt{"*args[2]*"^2+("*args[1]*"\\,"*args[3]*")^2}"
end
_brmd_builtin_call(::typeof(addprop),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:additive_proportional_error),),covers=(c.id,))
function _brmd_builtin_call(::typeof(s),c)
    BRMDescriptionFragment(prose=(_brmd_text(c,:thin_plate_spline),),
        equations=("f(x_j)=X_{\\mathrm{"*_brmd_text(c,:math_null)*"},j}\\beta+Z_{\\mathrm{"*_brmd_text(c,:math_penalized)*
            "},j}u,\\quad u\\mid\\tau\\sim\\mathcal N(0,\\tau^2 I)",),covers=(c.id,))
end
function _brmd_builtin_call(::typeof(t2),c)
    BRMDescriptionFragment(prose=(_brmd_text(c,:tensor_smooth),),
        equations=("f(x_j,z_j)=X_{0,j}\\beta+\\sum_{h\\in\\{rr,rn,nr\\}}Z_{h,j}u_h,\\quad u_h\\mid\\tau_h\\sim\\mathcal N(0,\\tau_h^2I)",),covers=(c.id,))
end
function _brmd_gp_fragment(c,approximate)
    approximate && haskey(c.keywords,:periodic) && return _brmd_hsgp_space_periodic_fragment(c)
    covariance=get(c.keywords,:cov,:exp_quad)
    covariance isa BRMDescriptionComponent && covariance.callable===cov_by &&
        return _brmd_hsgp_chosen_fragment(c,covariance,approximate)
    covname=covariance isa BRMDescriptionReference ? covariance.name : covariance
    axes=join(("\$"*brm_description_math(c,a)*"\$" for a in c.arguments),", ")
    prose=String[_brmd_text(c,approximate ? :hilbert_space_process : :gaussian_process;covariance=covname,axes)]
    equations=String[]
    covers=Any[c.id]
    if !approximate
        jitter=brm_description_math(c,get(c.keywords,:jitter,1e-9))
        push!(equations,"f\\mid\\ell,\\tau\\sim\\mathcal N(0,K)")
        if covname===:periodic
            period=brm_description_math(c,c.keywords.period)
            push!(equations,"K_{ab}=\\tau^2\\exp\\left(-\\frac{2\\sin^2(\\pi(x_a-x_b)/"*period*")}{\\ell^2}\\right)+"*jitter*"\\,\\mathbf1\\{a=b\\}")
        elseif covname===:exp_quad
            push!(equations,"K_{ab}=\\tau^2\\exp\\left(-\\frac12\\sum_r\\frac{(x_{ar}-x_{br})^2}{\\ell_r^2}\\right)+"*jitter*"\\,\\mathbf1\\{a=b\\}")
            push!(prose,_brmd_text(c,get(c.keywords,:iso,true)===true ? :isotropic_length_scale : :anisotropic_length_scale))
        else
            return nothing
        end
    elseif covname===:periodic
        period=brm_description_math(c,c.keywords.period)
        push!(equations,"f(x)=\\sum_{k=1}^{M}q_k\\left[z_{k,c}\\cos(2\\pi kx/"*period*")+z_{k,s}\\sin(2\\pi kx/"*period*")\\right]")
        push!(equations,"q_k=\\tau\\sqrt{2e^{-a}I_k(a)},\\quad a=\\ell^{-2},\\quad z_{k,c},z_{k,s}\\sim\\mathcal N(0,1)")
        push!(prose,_brmd_text(c,:periodic_harmonics))
        fitted=_brmd_hsgp_fitted(c)
        isnothing(fitted) || push!(prose,_brmd_text(c,:periodic_basis_size;size=only(fitted.K)))
    elseif covname===:exp_quad || _brm_hsgp_matern(_brm_hsgp_cov_name(covname))
        grouped=haskey(c.keywords,:by)
        z=grouped ? "z_{g(j),k}" : "z_k"
        push!(equations,"f(x_j)=\\sum_{k=1}^{M}\\phi_k(x_j)q_k"*z*",\\quad "*z*"\\sim\\mathcal N(0,1)")
        if covname===:exp_quad
            push!(equations,"q_k=\\tau\\prod_r(\\sqrt{2\\pi}\\ell_r)^{1/2}\\exp\\left(-\\frac14\\sum_r\\ell_r^2\\omega_{kr}^2\\right)")
        else
            # The Matérn spectral density over the term's `d` axes (decision 0l5dowx).
            nu=Dict(0.5=>"1/2",1.5=>"3/2",2.5=>"5/2")[_brm_hsgp_matern_nu(_brm_hsgp_cov_name(covname))]
            push!(equations,"q_k=\\tau\\left(\\frac{2^d\\pi^{d/2}\\Gamma(\\nu+d/2)(2\\nu)^{\\nu}}{\\Gamma(\\nu)}\\prod_r\\ell_r\\right)^{1/2}\\left(2\\nu+\\sum_r\\ell_r^2\\omega_{kr}^2\\right)^{-(\\nu+d/2)/2},\\quad\\nu="*nu)
        end
        push!(equations,_BRMD_SINE_BASIS)
        append!(prose,_brmd_hsgp_domain_prose(c,c.arguments))
        get(c.keywords,:iso,true)===true && push!(prose,_brmd_text(c,:isotropic_length_scale))
        grouped && push!(prose,_brmd_text(c,:grouped_basis_weights))
        if grouped && haskey(c.keywords,:cor)
            # The level prose describes `cor=` whole, a `multigroup(...)` call included.
            level=c.keywords[:cor]
            push!(prose,_brmd_hsgp_level_prose(c,level))
            level isa BRMDescriptionComponent &&
                append!(covers,(node.id for node in _brmd_inventory(level)))
        end
        orthogonal=get(c.keywords,:orthogonal_to,nothing)
        if orthogonal!==nothing
            # With `by=` the projection is fitted on each group's rows (decision 15hn91t).
            span,text=_brmd_hsgp_projection(orthogonal)
            per_group=grouped ? "^{(g)}" : ""
            push!(equations,_brmd_hsgp_projection_equation(c,span,per_group))
            push!(prose,_brmd_text(c,grouped ? Symbol(text,:_by_group) : text))
        end
        push!(prose,_brmd_text(c,:partial_centering))
    else
        return nothing
    end
    approximate && append!(prose,_brmd_hsgp_option_prose(c))
    BRMDescriptionFragment(; prose=Tuple(prose),equations=Tuple(equations),covers=Tuple(covers))
end

# The fitted basis of this very term, or `nothing` where none is recorded: a
# model-derived axis has no values to fit one to.
function _brmd_hsgp_fitted(c)
    key=get(c.provenance,:term_key,nothing)
    isnothing(key) && return nothing
    index=findfirst(e->isequal(e.term_key,key),c.fitted_constants)
    isnothing(index) ? nothing : c.fitted_constants[index].value
end
# A center and half-width to the decimal place of the half-width's last
# significant digit, so that a center of 2005.5 keeps its digits and rounding
# noise around 0 is 0. `aligned` says that the page's own rule
# (`_brmd_rounded`) would write this center differently.
function _brmd_fitted_domain(c,center,half_width)
    digits=brm_description_texts(c).digits
    isnothing(digits) && return (;center=string(center),half_width=string(half_width),aligned=false)
    # Digits before the decimal point are all kept, as in every other number.
    places=max(0,digits-1-floor(Int,log10(abs(half_width))))
    rounded=round(center;digits=places)
    written(x)=isinteger(x) && abs(x)<1e6 ? string(Int(x)) : string(x)
    (;center=written(rounded),half_width=written(round(half_width;digits=places)),
        aligned=!iszero(rounded) && rounded!=_brmd_rounded(digits,center))
end
# One paragraph per axis: the center, half-width and number of its sine functions.
function _brmd_hsgp_domain_prose(c,axes)
    fitted=_brmd_hsgp_fitted(c)
    fits=isnothing(fitted) ? nothing : get(fitted,:fits,nothing)
    isnothing(fits) && return String[]
    prose=map(zip(axes,fits,fitted.K)) do (axis,fit,size)
        (;center,half_width,aligned)=_brmd_fitted_domain(c,fit...)
        domain=_brmd_text(c,:approximation_domain;axis="\$"*brm_description_math(c,axis)*"\$",center,half_width,size)
        aligned ? domain*" "*_brmd_text(c,:approximation_domain_center) : domain
    end
    length(fits)>1 && push!(prose,_brmd_text(c,:approximation_basis_size;size=prod(fitted.K[1:length(fits)])))
    prose
end
# The options that change the function the basis defines, one sentence each.
function _brmd_hsgp_option_prose(c)
    k=c.keywords
    math(x)="\$"*brm_description_math(c,x)*"\$"
    prose=String[]
    isnothing(get(k,:rows,nothing)) || push!(prose,_brmd_text(c,:masked_rows;column=math(k.rows)))
    haskey(k,:anchor) && push!(prose,_brmd_text(c,:anchored_process;value=math(k.anchor)))
    haskey(k,:at) && push!(prose,_brmd_text(c,:gathered_rows;column=math(k.at)))
    haskey(k,:multiply) && push!(prose,_brmd_text(c,:multiplied_rows;column=math(k.multiply)))
    get(k,:extrapolate,:error)===:clamp && push!(prose,_brmd_text(c,:clamped_extrapolation))
    prose
end
# `hsgp(space...,time; periodic=:time)`: a sine basis over the spatial axes
# times the harmonics of a periodic kernel over the last one, each with its own
# length scale (`_sb_hsgp_space_periodic`).
function _brmd_hsgp_space_periodic_fragment(c)
    space,time=Base.front(c.arguments),last(c.arguments)
    t=brm_description_math(c,time)
    period=brm_description_math(c,c.keywords.period)
    prose=String[_brmd_text(c,:space_periodic_process;
        axes=join(("\$"*brm_description_math(c,a)*"\$" for a in space),", "),
        axis="\$"*t*"\$",period="\$"*period*"\$")]
    equations=String[
        "f(x,"*t*")=\\sum_{k=1}^{M}\\sum_{h=1}^{H}\\phi_k(x)\\,q_k r_h\\left[z_{kh,c}\\cos(2\\pi h\\,"*t*"/"*period*
            ")+z_{kh,s}\\sin(2\\pi h\\,"*t*"/"*period*")\\right],\\quad z_{kh,c},z_{kh,s}\\sim\\mathcal N(0,1)",
        "q_k=\\tau\\prod_r(\\sqrt{2\\pi}\\ell_1)^{1/2}\\exp\\left(-\\frac14\\sum_r\\ell_1^2\\omega_{kr}^2\\right)",
        "r_h=\\sqrt{2e^{-a}I_h(a)},\\quad a=\\ell_2^{-2}",
        _BRMD_SINE_BASIS]
    append!(prose,_brmd_hsgp_domain_prose(c,space))
    fitted=_brmd_hsgp_fitted(c)
    isnothing(fitted) || push!(prose,_brmd_text(c,:space_periodic_harmonics;size=last(fitted.K)))
    if get(c.keywords,:orthogonal_to,nothing)!==nothing
        span,text=_brmd_hsgp_projection(c.keywords.orthogonal_to)
        push!(equations,_brmd_hsgp_projection_equation(c,span,""))
        push!(prose,_brmd_text(c,text))
    end
    append!(prose,_brmd_hsgp_option_prose(c))
    BRMDescriptionFragment(;prose=Tuple(prose),equations=Tuple(equations),covers=(c.id,))
end
const _BRMD_SINE_BASIS="\\phi_k(x)=\\prod_r L_r^{-1/2}\\sin[\\omega_{kr}(x_r-c_r+L_r)],\\quad\\omega_{kr}=\\frac{k_r\\pi}{2L_r}"
_brmd_hsgp_projection_equation(c,span,per_group)=
    "\\Phi"*per_group*"_{\\mathrm{"*_brmd_text(c,:math_used)*"}}=(I-P"*per_group*"_{"*span*"})\\Phi"*per_group*"_{\\mathrm{"*_brmd_text(c,:math_raw)*"}}"
# `hsgp(...; cov = cov_by(code, K1, K2, …))` (decision 0a7g2lw): the kernel the
# code selects, which the fitted term records, described as that literal
# kernel, and the list it is chosen from. Without a record of the selection the
# term is described by its list alone.
function _brmd_hsgp_chosen_fragment(c,choice,approximate)
    approximate || return nothing
    kernel_name(a)=a isa NamedTuple && haskey(a,:value) ? a.value : a
    code=first(choice.arguments)
    listed=join(("`"*string(kernel_name(k))*"`" for k in Base.tail(choice.arguments)),", ")
    code_text=code isa BRMDescriptionReference ? "`"*string(code.name)*"`" : string(code)
    chosen=_brmd_text(c,:chosen_covariance;code=code_text,kernels=listed)
    covers=Any[c.id,(node.id for node in _brmd_inventory(choice))...]
    fitted=_brmd_hsgp_fitted(c)
    selected=isnothing(fitted) ? nothing : get(fitted,:cov,nothing)
    if selected isa Symbol
        literal=BRMDescriptionComponent(c.id,c.kind,c.callable,c.arguments,
            merge(c.keywords,(;cov=selected)),c.axes,c.outputs,c.priors,c.fitted_constants,
            c.children,c.provenance,c.notation,c.bindings)
        fragment=_brmd_gp_fragment(literal,true)
        fragment===nothing || return BRMDescriptionFragment(;
            prose=(fragment.prose...,chosen),equations=fragment.equations,
            covers=(fragment.covers...,covers...),notation=fragment.notation)
    end
    axes=join(("\$"*brm_description_math(c,a)*"\$" for a in c.arguments),", ")
    BRMDescriptionFragment(;prose=(_brmd_text(c,:hilbert_space_process;
        covariance=string("cov_by(",join((code isa BRMDescriptionReference ? code.name : code,
            (":"*string(kernel_name(k)) for k in Base.tail(choice.arguments))...),", "),")"),
        axes),chosen),
        covers=Tuple(covers))
end
# The directions an `orthogonal_to=` projection removes, and the text saying so.
# Grouping columns are references; the existing intercept/linear choices are symbols.
_brmd_hsgp_projection(orthogonal::BRMDescriptionReference) =
    ("Z_{\\mathrm{" * _brmd_escape(orthogonal.name) * "}}", :group_projection)
function _brmd_hsgp_projection(orthogonal::Tuple)
    groups = filter(x -> x isa BRMDescriptionReference, orthogonal)
    isempty(groups) && return _brmd_hsgp_projection(:intercept)
    ("[" * join(first.(_brmd_hsgp_projection.(groups)), ",") * "]", :group_projection)
end
_brmd_hsgp_projection(orthogonal::Symbol) = _brmd_hsgp_projection(Val(orthogonal))
_brmd_hsgp_projection(::Val{:linear}) = ("[1,x]", :orthogonal_projection)
_brmd_hsgp_projection(::Val{:intercept}) = ("1", :intercept_projection)
_brmd_builtin_call(::typeof(gp),c) = _brmd_gp_fragment(c,false)
_brmd_builtin_call(::typeof(hsgp),c) = _brmd_gp_fragment(c,true)
function _brmd_builtin_call(::typeof(me),c)
    BRMDescriptionFragment(prose=(_brmd_text(c,:measurement_error),),
        equations=(brm_description_math(c,c.arguments[1])*"\\mid x^*\\sim\\mathcal N(x^*,{"*brm_description_math(c,c.arguments[2])*"}^2)",),covers=(c.id,))
end

_brmd_builtin_call(::typeof(mi),c) = BRMDescriptionFragment(
    prose=(_brmd_text(c,c.provenance.observation_role===:covariate_draw ? :fresh_completion :
        haskey(c.keywords,:_brm_shares_total) ? :missing_entries_totals : :missing_entries),),covers=(c.id,))
function _brmd_builtin_call(::typeof(LKJCovarianceFactor),c)
    binding=get(c.provenance,:covariance_factor,nothing)
    isnothing(binding) && return nothing
    owner=c.provenance.owner
    scales=any(n->n.name==binding.scales,c.notation) ? brm_description_symbol(c,binding.scales) :
        "s_{"*_brmd_escape(owner)*"}"
    correlation=any(n->n.name==binding.correlation,c.notation) ? brm_description_symbol(c,binding.correlation) :
        "L_{"*_brmd_escape(owner)*",\\mathrm{"*_brmd_text(c,:math_correlation)*"}}"
    factor=brm_description_symbol(c,owner)
    BRMDescriptionFragment(
        prose=(_brmd_text(c,:covariance_factor),),
        equations=(factor*"=\\operatorname{diag}("*scales*")"*correlation,
            "\\Sigma_{"*_brmd_escape(owner)*"}="*factor*factor*"^{\\mathsf T}"),
        notation=((;name=binding.scales,symbol=scales,meaning=_brmd_text(c,:covariance_scales_meaning;owner)),
            (;name=binding.correlation,symbol=correlation,meaning=_brmd_text(c,:covariance_correlation_meaning;owner))),
        covers=(c.id,))
end
function _brmd_call_math(::typeof(brm_joint_column),args,_kwargs,c)
    "\\operatorname{"*_brmd_text(c,:math_column)*"}_{"*args[2]*";"*args[3]*"\\times "*args[4]*"}\\left("*args[1]*"\\right)"
end
_brmd_builtin_call(::typeof(brm_joint_column),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:joint_column)*" "*_brmd_text(c,c.provenance.observation_role===:covariate_draw ?
        :joint_column_draw : :joint_column_missing),),covers=(c.id,))
for f in (mo,mo1)
    @eval _brmd_builtin_call(::$(typeof(f)),c) = BRMDescriptionFragment(
        prose=(_brmd_text(c,:monotonic),),
        equations=("m(k)=\\sum_{h<k}\\zeta_h,\\quad\\zeta_h\\ge0,\\quad\\sum_h\\zeta_h=1,\\quad m(1)=0",),covers=(c.id,))
end
_brmd_builtin_call(::typeof(ar),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:autoregressive),),
    equations=("a_t=\\phi a_{t-1}+\\epsilon_t,\\quad\\phi=\\tanh(\\phi_{\\mathrm{"*_brmd_text(c,:math_raw)*
        "}}),\\quad\\epsilon_t\\sim\\mathcal N(0,1)",),covers=(c.id,))
# Without `cor` the levels are independent: no factor `L`.
_brmd_builtin_call(::typeof(cdar),c)=haskey(c.keywords,:cor) ? BRMDescriptionFragment(
    prose=(_brmd_text(c,:damped_walk),),
    equations=("\\delta_1=\\sigma Lz_1,\\quad\\delta_t=\\rho\\delta_{t-1}+\\sigma\\sqrt{1-\\rho^2}Lz_t,\\quad z_t\\sim\\mathcal N(0,I)",),covers=(c.id,)) :
    BRMDescriptionFragment(
    prose=(_brmd_text(c,:damped_walk_independent),),
    equations=("\\delta_1=\\sigma z_1,\\quad\\delta_t=\\rho\\delta_{t-1}+\\sigma\\sqrt{1-\\rho^2}z_t,\\quad z_t\\sim\\mathcal N(0,I)",),covers=(c.id,))
# A spatial field (`gmrf((east, north); …)`) has no time axis and one channel.
_brmd_builtin_call(::typeof(gmrf),c)=length(c.arguments)==1 ? _brmd_spatial_gmrf(c) :
    haskey(c.keywords,:multiresolution) ? BRMDescriptionFragment(
    prose=(_brmd_text(c,:space_time_gmrf_multiresolution),),
    equations=("f(s,t,c)=\\sigma\\sum_k b_{sk}(\\ell_s)z_k(t,c),\\quad\\sum_k b_{sk}^2=1",
        "\\operatorname{Cov}(f(s,t,c),f(s',t',c'))=\\sigma^2(b_s^\\mathsf{T}b_{s'})\\exp(-|t-t'|/\\ell_t)\\Omega_{cc'},\\quad\\rho=2\\ell_s"),
    covers=(c.id,)) : haskey(c.keywords,:neighbors) ? BRMDescriptionFragment(
    prose=(_brmd_text(c,:space_time_gmrf_vecchia),),
    equations=("K_{ij}=M_1(\\kappa r_{ij})\\exp(-|t_i-t_j|/\\ell_t),\\quad M_1(x)=xK_1(x),\\quad\\kappa=\\frac{\\sqrt2}{\\ell_s},\\quad\\rho=2\\ell_s",
        "x_i\\mid x_{N(i)}\\sim\\mathcal N(b_i^{\\mathsf T}x_{N(i)},F_i),\\quad b_i=K_{N(i)N(i)}^{-1}K_{N(i)i},\\quad F_i=1-K_{iN(i)}b_i",
        "f_i=\\sigma x_{i,c_i}"),
    covers=(c.id,)) : BRMDescriptionFragment(
    prose=(_brmd_text(c,:space_time_gmrf),),
    equations=("K=\\kappa^2 C+G,\\quad Q_s=\\frac{KC^{-1}K}{4\\pi\\kappa^2},\\quad\\kappa=\\frac{\\sqrt2}{\\ell_s},\\quad\\rho=2\\ell_s",
        "a_t=\\exp[-(t_t-t_{t-1})/\\ell_t],\\quad u_1\\sim\\mathcal N(0,\\Omega\\otimes Q_s^{-1}),\\quad u_t\\mid u_{t-1}\\sim\\mathcal N(a_tu_{t-1},(1-a_t^2)\\Omega\\otimes Q_s^{-1})",
        "f_i=\\sigma\\sum_{v\\in\\triangle_i}w_{iv}u_{v,c_i,t_i},\\quad\\sum_v w_{iv}=1"),
    covers=(c.id,))
_brmd_spatial_gmrf(c)=haskey(c.keywords,:multiresolution) ? BRMDescriptionFragment(
    prose=(_brmd_text(c,:spatial_gmrf_multiresolution),),
    equations=("f(s)=\\sigma\\sum_k b_{sk}(\\ell_s)z_k,\\quad\\sum_k b_{sk}^2=1,\\quad z_k\\sim\\mathcal N(0,1)",
        "\\operatorname{Cov}(f(s),f(s'))=\\sigma^2 b_s^\\mathsf{T}b_{s'},\\quad\\rho=2\\ell_s"),
    covers=(c.id,)) : haskey(c.keywords,:neighbors) ? BRMDescriptionFragment(
    prose=(_brmd_text(c,:spatial_gmrf_vecchia),),
    equations=("K_{ij}=M_1(\\kappa r_{ij}),\\quad M_1(x)=xK_1(x),\\quad\\kappa=\\frac{\\sqrt2}{\\ell_s},\\quad\\rho=2\\ell_s",
        "x_i\\mid x_{N(i)}\\sim\\mathcal N(b_i^{\\mathsf T}x_{N(i)},F_i),\\quad b_i=K_{N(i)N(i)}^{-1}K_{N(i)i},\\quad F_i=1-K_{iN(i)}b_i",
        "f_i=\\sigma x_i"),
    covers=(c.id,)) : BRMDescriptionFragment(
    prose=(_brmd_text(c,:spatial_gmrf),),
    equations=("K=\\kappa^2 C+G,\\quad Q_s=\\frac{KC^{-1}K}{4\\pi\\kappa^2},\\quad\\kappa=\\frac{\\sqrt2}{\\ell_s},\\quad\\rho=2\\ell_s",
        "u\\sim\\mathcal N(0,Q_s^{-1})",
        "f_i=\\sigma\\sum_{v\\in\\triangle_i}w_{iv}u_v,\\quad\\sum_v w_{iv}=1"),
    covers=(c.id,))
# Temporal terms require their recurrence, rather than just a term caption.
# `rw`'s law follows its `order` and `sum_to_zero` keywords (literal values).
function _brmd_builtin_call(::typeof(rw),c)
    (; order, sum_to_zero) = _brm_rw_options(c.keywords)
    sum_to_zero ? BRMDescriptionFragment(
        prose=(_brmd_text(c,:random_walk_sum_to_zero),),
        equations=(order==1 ?
            "\\log p(f)=-(n-1)\\log\\sigma-\\frac{1}{2\\sigma^2}\\sum_{t=2}^{n}(f_t-f_{t-1})^2+\\log\\mathcal N\\!\\left(\\textstyle\\sum_t f_t\\mid 0,\\,0.001\\,n\\,\\sigma\\right)" :
            "\\log p(f)=-(n-2)\\log\\sigma-\\frac{1}{2\\sigma^2}\\sum_{t=2}^{n-1}(f_{t+1}-2f_t+f_{t-1})^2+\\log\\mathcal N\\!\\left(\\textstyle\\sum_t f_t\\mid 0,\\,0.001\\,n\\,\\sigma\\right)",),
        covers=(c.id,)) :
    order==1 ? BRMDescriptionFragment(
        prose=(_brmd_text(c,:random_walk),),
        equations=("f_1=0,\\quad f_{t+1}=f_t+\\sigma z_t,\\quad z_t\\sim\\mathcal N(0,1)",),covers=(c.id,)) :
    BRMDescriptionFragment(
        prose=(_brmd_text(c,:random_walk_second_order),),
        equations=("f_1=0,\\quad f_2=\\sigma z_1,\\quad f_{t+1}-2f_t+f_{t-1}=\\sigma z_t,\\quad z_t\\sim\\mathcal N(0,1)",),
        covers=(c.id,))
end
# The areal field's law depends on `type=`; the keyword rides on the call.
function _brmd_builtin_call(::typeof(car),c)
    type=get(c.keywords,:type,nothing)
    # a literal `type=:bym2` is snapshotted as a reference to its name
    type isa BRMDescriptionReference && (type=type.name)
    common=_brmd_text(c,:areal_effect)
    type===:bym2 ? BRMDescriptionFragment(
        prose=(common*" "*_brmd_text(c,:areal_bym2),),
        equations=("b_k=\\sigma\\left(\\sqrt{\\rho/s_{c(k)}}\\,\\phi_k+\\sqrt{1-\\rho}\\,\\theta_k\\right),\\quad\\theta_k\\sim\\mathcal N(0,1)",
            "\\log p(\\phi)=-\\tfrac12\\sum_{i\\sim j}(\\phi_i-\\phi_j)^2+\\sum_c\\log\\mathcal N\\!\\left(\\textstyle\\sum_{k\\in c}\\phi_k\\mid 0,\\,0.001\\,n_c\\right)"),
        covers=(c.id,)) :
    get(c.keywords,:scaled,false)===true ? BRMDescriptionFragment(
        prose=(common*" "*_brmd_text(c,:areal_icar_scaled),),
        equations=("b_k=\\sigma\\,\\phi_k/\\sqrt{s_{c(k)}}\\ (d_k>0),\\quad b_k=\\sigma\\,\\theta_k\\ (d_k=0),\\quad\\theta_k\\sim\\mathcal N(0,1)",
            "\\log p(\\phi)=-\\tfrac12\\sum_{i\\sim j}(\\phi_i-\\phi_j)^2+\\sum_c\\log\\mathcal N\\!\\left(\\textstyle\\sum_{k\\in c}\\phi_k\\mid 0,\\,0.001\\,n_c\\right)"),
        covers=(c.id,)) :
    BRMDescriptionFragment(
        prose=(common*" "*_brmd_text(c,:areal_icar_isolated),),
        equations=("b_k=\\sigma\\,\\phi_k",
            "\\log p(\\phi)=-\\tfrac12\\sum_{i\\sim j}(\\phi_i-\\phi_j)^2+\\sum_c\\log\\mathcal N\\!\\left(\\textstyle\\sum_{k\\in c}\\phi_k\\mid 0,\\,0.001\\,n_c\\right)"),
        covers=(c.id,))
end
_brmd_builtin_call(::typeof(dar),c) = BRMDescriptionFragment(
    prose=(_brmd_text(c,:differenced_autoregressive),),
    equations=("d_t=\\rho d_{t-1}+\\sigma z_t,\\quad f_{t+1}=f_t+d_t,\\quad z_t\\sim\\mathcal N(0,1)",),covers=(c.id,))

function _brmd_builtin_fragment(c)
    _brmd_builtin_kind(Val(c.kind),c)
end
_brmd_builtin_kind(::Val{:call},c) = _brmd_dotted_array_call(c) ? nothing :
    _brmd_whole_array(c.keywords) ? _brmd_whole_array_fragment(c.callable,c) :
    _brmd_builtin_call(c.callable,c)
_brmd_builtin_kind(::Val{:submodel},c) = BRMDescriptionFragment(covers=(c.id,))
_brmd_builtin_kind(::Val{:submodel_output},c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:submodel_output;owner=c.provenance.owner),),covers=(c.id,))
function _brmd_builtin_kind(::Val{:syntax},c)
    c.callable in (:block,:tuple,:vect,:ref,:(=),:return,:->,:.,:(::),:kw,:parameters) || return nothing
    c.callable===:(=) && first(c.arguments) isa BRMDescriptionReference &&
        return _brmd_assignment_fragment(c,_brmd_cell_name_math(c,first(c.arguments).name),last(c.arguments))
    BRMDescriptionFragment(covers=(c.id,))
end
# A sampled declaration inside a statement body. In a `@plate` cell it is a cell
# latent, one of the cell's statements.
_brmd_builtin_kind(::Val{:parameter},c) = isnothing(_brmd_cell_plate(c)) ||
    !(first(c.arguments) isa BRMDescriptionReference) ? BRMDescriptionFragment(covers=(c.id,)) :
    _brmd_plate_latent_fragment(c)
_brmd_builtin_kind(::Val{:assignment},c) = _brmd_assignment_fragment(c,
    brm_description_math(c,c.arguments[1]),c.arguments[2];
    prose=(_brmd_text(c,:assignment;owner=c.provenance.owner),))

function _brmd_assignment_fragment(c,lhs,rhs;prose=())
    definitions=String[]; notes=NamedTuple[]; counter=Ref(0)
    reduced=length(lhs*brm_description_math(c,rhs))<=160 ? rhs :
        _brmd_compact_expression(c,rhs,definitions,notes,counter;root=true)
    localcontext=_brmd_render_context(c;notation=(c.notation...,notes...))
    BRMDescriptionFragment(prose=prose,
        equations=(_brmd_assignment_equation(localcontext,lhs,reduced),definitions...),
        notation=Tuple(notes),covers=(c.id,))
end

# Line breaks follow the public expression structure. No labels, arguments or
# fitted values are clipped, and these relations never cover a scientific child.
function _brmd_sum_equation(lhs,terms)
    body=isempty(terms) ? "0" : join(terms," + ")
    length(lhs*body)<=_BRMD_SUM_WIDTH && return lhs*"="*body
    rows=(lhs*"&="*first(terms),("&\\quad + "*t for t in terms[2:end])...)
    "\\begin{aligned}"*join(rows,"\\\\\n")*"\\end{aligned}"
end
function _brmd_addends(c,x)
    x isa BRMDescriptionComponent && x.callable===(+) ?
        Tuple(t for a in x.arguments for t in _brmd_addends(c,a)) : (brm_description_math(c,x),)
end

function _brmd_call_equation(c,lhs,rhs,relation)
    ordinary=lhs*relation*brm_description_math(c,rhs)
    args=(map(a->brm_description_math(c,a),rhs.arguments)...,
        (_brmd_identifier(k)*"="*brm_description_math(c,v) for (k,v) in _brmd_written_keywords(rhs.keywords))...)
    isempty(args) && return ordinary
    rows=String[lhs*"&"*relation*_brmd_identifier(_brmd_call_name(rhs))*"\\bigl("]
    append!(rows,("&\\quad "*a*(i==length(args) ? "\\bigr)" : ",") for (i,a) in enumerate(args)))
    "\\begin{aligned}"*join(rows,"\\\\\n")*"\\end{aligned}"
end
function _brmd_distribution_equation(c,lhs,rhs)
    # End the control word even when the following law starts with a letter.
    ordinary=lhs*"\\sim{}"*_brmd_distribution_math(c,rhs)
    length(ordinary)<=160 && return ordinary
    rhs isa BRMDescriptionComponent && rhs.kind===:call &&
        _brmd_law(rhs.callable)===nothing || return ordinary
    _brmd_call_equation(c,lhs,rhs,"\\sim")
end
_brmd_population_addends(c,x,prose)=x isa BRMDescriptionComponent && x.callable===(+) ?
    Tuple(t for a in x.arguments for t in _brmd_population_addends(c,a,prose)) : (_brmd_term_math(c,x,prose),)
function _brmd_builtin_kind(::Val{:predictor},c)
    lhs,rhs=c.arguments
    # A `@plate` cell's statements and collected value are its own description.
    rhs isa BRMDescriptionComponent && rhs.callable===kernel && !isnothing(_brmd_cell_plate(rhs)) &&
        return BRMDescriptionFragment(covers=(c.id,))
    columns=c.provenance.design_columns
    definitions=String[]
    notation=NamedTuple[]
    factor_prose=String[]
    if columns===nothing
        terms=_brmd_population_addends(c,rhs,factor_prose)
        hasintercept=any(t->occursin("Intercept",t),terms)
    else
        expanded=Tuple(_brmd_beta(c,col.label)*(col.label===:Intercept ? "" : "\\,"*_brmd_column_math(c,col)) for col in columns)
        fixed=length(join(expanded," + "))<=_BRMD_SUM_WIDTH ? expanded :
            _brmd_compact_design(c,columns,expanded,definitions,notation,factor_prose)
        extras=_brmd_extra_terms(c,rhs,factor_prose)
        terms=(fixed...,extras...)
        hasintercept=any(col->col.label===:Intercept,columns)
    end
    equation=_brmd_sum_equation(brm_description_math(c,lhs),terms)
    prose=_brmd_text(c,:predictor;owner=c.provenance.owner)*" "*
        _brmd_text(c,hasintercept ? :population_intercept : :no_population_intercept)
    BRMDescriptionFragment(prose=(prose,factor_prose...),equations=(equation,definitions...),notation=Tuple(notation),covers=(c.id,))
end

# A bare string column on Stan uses adjacent design indicators, with the
# priors addressed by column. Only collect top-level indicators of one block.
# An interaction's indicators are dependencies of its individual columns.
_brmd_design_factor(col)=!isnothing(col.preprocess) && col.preprocess.kind===:population_factor_dummy
function _brmd_compact_design(c,columns,expanded,definitions,notation,prose)
    terms=String[]
    k=1
    while k<=length(columns)
        col=columns[k]
        if _brmd_design_factor(col)
            j=k
            while j<length(columns) && _brmd_design_factor(columns[j+1]) &&
                    columns[j+1].effect_block===col.effect_block
                j+=1
            end
            if length(join(expanded[k:j]," + "))>_BRMD_SUM_WIDTH
                reference=col.label in col.effect_addresses ? nothing : _brmd_design_level(col,1)
                values=(_brmd_design_level(columns[i]) for i in k:j)
                push!(terms,_brmd_factor_sum(c,col.source,col.effect_block,values,reference,prose))
            else
                append!(terms,expanded[k:j])
            end
            k=j+1
        else
            coordinate=_brmd_prepared_coordinate(c,col,k,definitions,notation)
            push!(terms,_brmd_beta(c,col.label)*(col.label===:Intercept ? "" : "\\,"*coordinate))
            k+=1
        end
    end
    terms
end
function _brmd_design_level(column,level=column.preprocess.const_.level)
    k=column.preprocess.const_
    haskey(k,:ref) ? _brm_factor_level_value(k,level) : k.levels[level]
end

function _brmd_prepared_coordinate(c,column,k,definitions,notation)
    p=column.preprocess
    isnothing(p) && return _brmd_column_math(c,column)
    p.kind in (:center,:zscale,:standardize,:missing_center,:missing_zscale,:missing_standardize) ||
        return _brmd_column_math(c,column)
    owner=c.provenance.owner
    sub=_brmd_escape(owner)*","*string(k)
    x="\\widetilde X_{"*sub*",j}"
    center="c_{"*sub*"}"
    scale="s_{"*sub*"}"
    scaled=!(p.kind in (:center,:missing_center))
    if p.kind in (:missing_center,:missing_zscale,:missing_standardize)
        mean=p.const_.fit.mean
        sd=p.const_.fit.scale
    elseif scaled
        fitted=p.const_ isa NamedTuple ? Tuple(values(p.const_)) : p.const_
        mean,sd=fitted
    else
        mean=p.const_
        sd=nothing
    end
    raw=brm_description_math(c,p.raw_ref)
    push!(definitions,x*"="*(scaled ? "\\frac{"*raw*"-"*center*"}{"*scale*"}" : raw*"-"*center))
    push!(definitions,center*"="*brm_description_math(c,mean))
    scaled && push!(definitions,scale*"="*brm_description_math(c,sd))
    meaning=_brmd_text(c,:prepared_column_meaning;kind=p.kind,column=column.label,owner)
    push!(notation,(;name=(:prepared_column,owner,column.label),symbol=x,meaning,axis=:observation))
    push!(notation,(;name=(:fitted,owner,column.label,:center),symbol=center,meaning=_brmd_text(c,:centering_constant_meaning;column=column.label,owner)))
    scaled && push!(notation,(;name=(:fitted,owner,column.label,:scale),symbol=scale,meaning=_brmd_text(c,:scaling_constant_meaning;column=column.label,owner)))
    x
end

function _brmd_column_math(c,column)
    p=column.preprocess
    isnothing(p) && return get(column,:term,nothing)!==nothing ?
        _brmd_covariate_math(c,column.term) : column.source===nothing ? "1" : brm_description_symbol(c,column.source)
    if p.kind===:interaction
        operands=map(p.raw_ref) do label
            found=filter(dep->dep.label===label,p.dependencies)
            isempty(found) ? brm_description_symbol(c,label) : _brmd_column_math(c,only(found))
        end
        return join(operands,"\\,")
    elseif p.kind in (:population_factor_dummy,:ranef_factor_dummy)
        level=_brmd_design_level(column)
        return "\\mathbf1\\{"*brm_description_symbol(c,column.source)*"="*brm_description_math(c,level)*"\\}"
    elseif p.kind===:center
        return "("*brm_description_math(c,p.raw_ref)*"-"*_brmd_number(c,p.const_)*")"
    elseif p.kind in (:zscale,:standardize)
        anchor=p.const_
        fitted=anchor isa NamedTuple ? Tuple(values(anchor)) : anchor
        return "\\frac{"*brm_description_math(c,p.raw_ref)*"-"*_brmd_number(c,fitted[1])*"}{"*_brmd_number(c,fitted[2])*"}"
    elseif p.kind===:protect
        return brm_description_math(c,p.raw_ref)
    elseif p.kind in (:missing_center,:missing_zscale,:missing_standardize)
        fit=p.const_.fit
        centered="("*brm_description_math(c,p.raw_ref)*"-"*_brmd_number(c,fit.mean)*")"
        return p.kind===:missing_center ? centered : "\\frac{"*centered*"}{"*_brmd_number(c,fit.scale)*"}"
    end
    "X_{"*_brmd_escape(column.label)*",j}"
end
_brmd_extra_terms(_c,_x,_prose)=()
function _brmd_extra_terms(c,x::BRMDescriptionReference,prose)
    factor=_brmd_factor_math(c,x.name,prose)
    isnothing(factor) ? () : (factor,)
end
function _brmd_extra_terms(c,x::BRMDescriptionComponent,prose)
    x.callable===(+) && return Tuple(t for a in x.arguments for t in _brmd_extra_terms(c,a,prose))
    _sb_is_direct_term(x.callable) || x.callable in (|,doublepipe,factor,kernel) ?
        (_brmd_term_math(c,x,prose),) : ()
end
function _brmd_builtin_kind(::Val{:observation},c)
    lhs,rhs=c.arguments
    role=c.provenance.observation_role
    owner=c.provenance.owner
    prose= role===:conditioned ? _brmd_text(c,:observation_conditioned;owner) :
           role===:held_out ? _brmd_text(c,:observation_held_out;owner) :
           role===:latent_parameter ? _brmd_text(c,:observation_latent_parameter;owner) :
           role===:covariate_draw ? _brmd_text(c,:observation_covariate_draw;owner) :
           role===:partially_observed ? _brmd_text(c,:observation_partially_observed;owner,
               observed=c.provenance.observed_entries,missing=c.provenance.missing_entries) :
           _brmd_text(c,:observation_unconditioned;owner)
    law=rhs isa BRMDescriptionComponent ? _brmd_law(rhs.callable) : nothing
    isnothing(law) || (prose*=" "*_brmd_law_prose(c,Val(law)))
    equation=brm_description_math(c,lhs)*"\\sim{}"*_brmd_distribution_math(c,rhs)
    if length(equation)<=160 || _brmd_has_coordinates(rhs)
        return BRMDescriptionFragment(prose=(prose,),equations=(equation,),covers=(c.id,))
    end
    definitions=String[]; notes=NamedTuple[]; counter=Ref(0)
    reduced=_brmd_compact_expression(c,rhs,definitions,notes,counter;root=true)
    localcontext=_brmd_render_context(c;notation=(c.notation...,notes...))
    equation=_brmd_distribution_equation(localcontext,brm_description_math(localcontext,lhs),reduced)
    BRMDescriptionFragment(prose=(prose,),equations=(equation,definitions...),notation=Tuple(notes),covers=(c.id,))
end

function _brmd_render_context(c;notation=c.notation,provenance=c.provenance)
    BRMDescriptionComponent(c.id,c.kind,c.callable,c.arguments,c.keywords,c.axes,
        c.outputs,c.priors,c.fitted_constants,c.children,provenance,notation,c.bindings)
end
function _brmd_compact_expression(c,x,definitions,notes,counter;root=false,seen=())
    length(brm_description_math(c,x))<=100 && return x
    # A `@plate` cell's input is its authored read, never its formal's binding.
    if x isa BRMDescriptionReference && x.axis!==:cell && !(x.name in seen) && isnothing(_brmd_plate_read_of(c,x.name))
        aliases=filter(b->b.name===x.name && b.role in (:alias,:constant),c.bindings)
        if length(aliases)==1 && !isequal(only(aliases).value,x)
            return _brmd_compact_expression(c,only(aliases).value,definitions,notes,counter;
                root,seen=(seen...,x.name))
        end
    end
    if x isa BRMDescriptionComponent
        # A sum over a plate's rows is one term: its elementwise body stays whole.
        whole=x.callable===sum && !isnothing(_brmd_plate_sum_math(c,x))
        args=whole ? x.arguments : map(a->_brmd_compact_expression(c,a,definitions,notes,counter;seen),x.arguments)
        kwargs=whole ? x.keywords : map(a->_brmd_compact_expression(c,a,definitions,notes,counter;seen),x.keywords)
        reduced=BRMDescriptionComponent(x.id,x.kind,x.callable,args,kwargs,x.axes,
            x.outputs,x.priors,x.fitted_constants,x.children,x.provenance,x.notation,x.bindings)
    elseif x isa Union{Tuple,NamedTuple}
        reduced=map(a->_brmd_compact_expression(c,a,definitions,notes,counter;seen),x)
    else
        return x
    end
    root && return reduced
    counter[]+=1
    key=(:description_expression,c.id,counter[])
    scope=get(c.provenance,:description_expression_scope,string(get(c.provenance,:description_number,0)))
    symbol="\\xi_{"*scope*","*string(counter[])*"}"
    push!(notes,(;name=key,symbol,meaning=_brmd_text(c,:intermediate_expression_meaning),
        part_of=get(c.provenance,:owner,nothing)))
    localcontext=_brmd_render_context(c;notation=(c.notation...,notes...))
    push!(definitions,_brmd_assignment_equation(localcontext,symbol,reduced))
    BRMDescriptionReference(:intermediate_expression,:local,key)
end
# The name a level-correlated block's `gr(g; cor=...)` reads (the sampled
# declaration or the known matrix's data field), or `nothing`.
function _brmd_ranef_level_correlation(d,b)
    _ranef_level_correlated(b.family) || return nothing
    bindings=hasproperty(d.plan,:bindings) ? d.plan.bindings : Dict()
    binding=get(bindings,b.binding,nothing)
    isnothing(binding) ? nothing : get(binding,:level_correlation,nothing)
end
_brmd_level_correlation_name(x::BRMDescriptionReference)=x.name
_brmd_level_correlation_name(x)=x
# A grouped HSGP's `cor=`: a constant level correlation, or the multigroup
# coherence `multigroup(Omega, tau)` (src/level_correlation.jl).
_brmd_hsgp_level_prose(c,x)=_brmd_text(c,:level_correlated_basis_weights;
    correlation=_brmd_level_correlation_name(x))
function _brmd_hsgp_level_prose(c,x::BRMDescriptionComponent)
    x.callable===multigroup || return _brmd_text(c,:level_correlated_basis_weights;
        correlation=_brmd_level_correlation_name(x))
    # `multigroup((x, y), lambda; k)`: coordinates in place of a correlation.
    first(x.arguments) isa Tuple || return _brmd_text(c,:multigroup_basis_weights;
        correlation=_brmd_level_correlation_name(x.arguments[1]),
        tau=_brmd_level_correlation_name(x.arguments[2]))
    names(fields)=join(("`"*string(_brmd_level_correlation_name(a))*"`" for a in fields),", ")
    # `multigroup((x, y); k)` leaves the spatial scale to the term: λ.
    own=length(x.arguments)==1
    lambda=own ? "λ" : _brmd_level_correlation_name(x.arguments[2])
    approximation=haskey(x.keywords,:inducing) ?
        _brmd_text(c,:multigroup_coordinate_positions;positions=names(x.keywords[:inducing]),lambda) :
        _brmd_text(c,Symbol(:multigroup_coordinate_,
                _brmd_level_correlation_name(get(x.keywords,:method,:hsgp)));
            k=get(x.keywords,:k,_BRM_MULTIGROUP_COORDINATE_K),
            c=get(x.keywords,:c,_BRM_MULTIGROUP_HSGP_C),lambda)
    _brmd_text(c,:multigroup_coordinate_basis_weights;coordinates=names(first(x.arguments)),lambda)*
        " "*approximation*(own ? " "*_brmd_text(c,:multigroup_coordinate_own_lambda) : "")
end
# How a block's margins correlate (`_brmd_block_correlation`), as one sentence.
_brmd_correlation_text(::Val{:estimated}) = :correlated_margins
_brmd_correlation_text(::Val{:known}) = :known_correlation
_brmd_correlation_text(::Val{:identity}) = :identity_correlation
_brmd_correlation_text(::Val{:none}) = :uncorrelated_margins
function _brmd_builtin_kind(::Val{:random_effect},c)
    k=c.keywords
    id=_brmd_block_math(c,_brmd_local_id(c))
    subscript=k.by===nothing ? id : id*",s(i)"
    D="D_{"*subscript*"}"; omega="\\Omega_{"*subscript*"}"; L="L_{"*subscript*"}"; C="C_{"*subscript*"}"
    # A correlation held at the identity leaves the margins independent.
    correlation=get(k,:correlation,k.correlated ? :estimated : :none)
    correlated=correlation in (:estimated,:known)
    covariance=correlated ? D*omega*D : D*"^2"
    prose=join((_brmd_text(c,:group_deviations;group=k.group,n_terms=k.n_terms,n_groups=k.n_groups),
        _brmd_text(c,k.shared ? :shared_covariance_block : :independent_covariance_block),
        _brmd_text(c,_brmd_correlation_text(Val(correlation))))," ")
    k.by===nothing || (prose*=" "*_brmd_text(c,:stratified_covariance))
    level=get(k,:level_correlation,nothing)
    isnothing(level) || (prose*=" "*_brmd_text(c,:level_correlated_groups;correlation=level))
    haskey(k,:total) && (prose*=" "*_brmd_text(c,:exact_total_deviations;owner=last(k.total)))
    nu=get(k,:student_t_nu,nothing)
    law=isnothing(nu) ? "\\sim\\mathcal N_{"*string(k.n_terms)*"}(0,"*covariance*")" :
        "\\sim t_{"*brm_description_math(c,nu)*","*string(k.n_terms)*"}(0,"*covariance*")"
    mixture=isnothing(nu) ? () : ("\\mathbf b_{"*id*",i}=\\sqrt{w_{"*id*",i}}\\,\\mathbf u_{"*id*",i},\\quad "*
        "\\mathbf u_{"*id*",i}\\sim\\mathcal N_{"*string(k.n_terms)*"}(0,"*covariance*"),\\quad "*
        "w_{"*id*",i}\\sim\\operatorname{InvGamma}\\left(\\tfrac{"*brm_description_math(c,nu)*"}{2},\\tfrac{"*
        brm_description_math(c,nu)*"}{2}\\right)",)
    isnothing(nu) || (prose*=" "*_brmd_text(c,:student_t_deviations;nu=nu isa Symbol ? "`$nu`" : nu))
    margins=Tuple(m for m in k.margins if m.predictor isa Symbol)
    design=Tuple("\\mathbf z_{"*_brmd_escape(owner)*","*id*",j}=["*
        join((m.predictor!==owner ? "0" : m.coefficient===:Intercept ? "1" : brm_description_symbol(c,m.coefficient)
            for m in margins),",")*"]" for owner in unique(m.predictor for m in margins))
    definition=correlated ? omega*"="*L*L*"^{\\mathsf T},\\quad "*C*"="*D*L : C*"="*D
    BRMDescriptionFragment(prose=(prose,),equations=("\\mathbf b_{"*id*",i}"*law,mixture...,
        definition*",\\quad "*D*"=\\operatorname{diag}(\\mathrm{SD}_{"*subscript*"})",design...),covers=(c.id,))
end
# A known matrix (a correlation `cor(:, ID) = R`) keeps its rows and columns.
_brmd_point_mass_math(c,x)=brm_description_math(c,x)
_brmd_point_mass_math(c,x::NamedTuple)=haskey(x,:size) && haskey(x,:values) && length(x.size)==2 ?
    _brmd_matrix_math(c,x) : brm_description_math(c,x)
_brmd_matrix_math(c,x::NamedTuple)=begin
    rows,cols=x.size
    "\\begin{bmatrix}"*join((join((_brmd_number(c,x.values[r+(j-1)*rows]) for j in 1:cols),"&") for r in 1:rows),"\\\\")*"\\end{bmatrix}"
end
function _brmd_builtin_kind(::Val{:total_effect},c)
    k=c.keywords
    blocks=map(key->_brmd_block_math(c,key),k.blocks)
    beta="\\boldsymbol\\beta="*"\\left["*join((_brmd_beta(c,label) for label in k.population_columns),",")*"\\right]^{\\mathsf T}"
    deviations="\\mathbf b_{i}=\\left["*join(("\\mathbf b_{"*b*",i}" for b in blocks),",")*"\\right]^{\\mathsf T}"
    sds="\\left["*join(("\\mathrm{SD}_{"*b*"}" for b in blocks),",")*"\\right]"
    sd="\\operatorname{diag}\\left("*sds*"\\right)"
    precision="\\operatorname{diag}(q)"*(isempty(k.mixture) ? "" : "\\operatorname{diag}(\\lambda)")
    prose=String[_brmd_text(c,:exact_total_effect;owner=c.provenance.owner,group=k.group,
        columns=join((string(l) for l in k.population_columns),", "))]
    isempty(k.mixture) || push!(prose,_brmd_text(c,:student_t_scale_mixture))
    any(iszero,k.precision) && push!(prose,_brmd_text(c,:zero_precision))
    group_columns=get(k,:group_columns,())
    isempty(group_columns) && return BRMDescriptionFragment(prose=Tuple(prose),equations=(
        "\\mathbf t_{i}=A\\boldsymbol\\beta+\\mathbf b_{i},\\quad "*beta*",\\quad "*deviations,
        "A="*_brmd_matrix_math(c,k.A)*",\\quad m="*brm_description_math(c,k.location)*",\\quad q="*brm_description_math(c,k.precision),
        "p(\\mathbf t\\mid\\mathrm{SD})="*_brmd_law_math(c,Val(:exact_total),(sds,)),
        "\\boldsymbol\\beta\\mid\\mathbf t\\sim\\mathcal N\\left(Q^{-1}h,Q^{-1}\\right),\\quad Q="*precision*"+J\\,A^{\\mathsf T}"*sd*"^{-2}A,\\quad h="*precision*"m+A^{\\mathsf T}"*sd*"^{-2}\\sum_{i=1}^{J}\\mathbf t_{i}"),
        covers=(c.id,))
    push!(prose,_brmd_text(c,length(group_columns)==1 ? :group_level_predictor : :group_level_predictors;
        columns=join(("`$l`" for l in group_columns),", "),group=k.group))
    weights="\\mathbf w_{i}=\\left["*join((label in group_columns ? "{"*brm_description_symbol(c,label)*"}_{i}" : "1"
        for label in k.population_columns),",")*"\\right]^{\\mathsf T}"
    rows="\\mathbf a_{k}"
    BRMDescriptionFragment(prose=Tuple(prose),equations=(
        "\\mathbf t_{i}=A(\\mathbf w_{i}\\circ\\boldsymbol\\beta)+\\mathbf b_{i},\\quad "*beta*",\\quad "*weights*",\\quad "*deviations,
        "A="*_brmd_matrix_math(c,k.A)*",\\quad m="*brm_description_math(c,k.location)*",\\quad q="*brm_description_math(c,k.precision),
        "p(\\mathbf t\\mid\\mathrm{SD})="*_brmd_exact_total_math(sds,true),
        "\\boldsymbol\\beta\\mid\\mathbf t\\sim\\mathcal N\\left(Q^{-1}h,Q^{-1}\\right),\\quad Q="*precision*"+\\sum_{k}\\mathrm{SD}_{k}^{-2}\\,("*rows*rows*"^{\\mathsf T})\\circ(W^{\\mathsf T}W),\\quad h="*precision*"m+\\sum_{k}\\mathrm{SD}_{k}^{-2}\\,"*rows*"\\circ(W^{\\mathsf T}\\mathbf t_{\\cdot k})",
        _brmd_text(c,:math_total_row)*",\\quad \\mathbf t_{\\cdot k}=[t_{1k},\\ldots,t_{Jk}]^{\\mathsf T}"),
        covers=(c.id,))
end
_brmd_builtin_kind(::Val{K},_c) where K = nothing

function _brmd_assignment_equation(c,lhs,rhs)
    ordinary=lhs*"="*brm_description_math(c,rhs)
    length(ordinary)<=160 && return ordinary
    if rhs isa NamedTuple
        args=Tuple(_brmd_identifier(k)*"="*brm_description_math(c,v) for (k,v) in pairs(rhs))
        rows=(lhs*"&=\\bigl\\{",("&\\quad "*a*(i==length(args) ? "\\bigr\\}" : ";") for (i,a) in enumerate(args))...)
        return "\\begin{aligned}"*join(rows,"\\\\\n")*"\\end{aligned}"
    end
    rhs isa BRMDescriptionComponent || return ordinary
    rhs.callable===(+) && return _brmd_sum_equation(lhs,_brmd_addends(c,rhs))
    if rhs.kind===:syntax && rhs.callable in (:tuple,:vect)
        args=map(a->brm_description_math(c,a),rhs.arguments)
        rows=(lhs*"&=\\bigl[",("&\\quad "*a*(i==length(args) ? "\\bigr]" : ",") for (i,a) in enumerate(args))...)
        return "\\begin{aligned}"*join(rows,"\\\\\n")*"\\end{aligned}"
    end
    rhs.kind===:call && !(rhs.callable in (+,-,*,/,^,exp,log,sqrt,logistic,logit)) &&
        !_brmd_inline_link(rhs.callable) &&
        _brmd_law(rhs.callable)===nothing || return ordinary
    _brmd_call_equation(c,lhs,rhs,"=")
end

function _brmd_notation(d,labels)
    # An exact-total scale carrier is rendered as its blocks' SDs, never by name.
    carriers=Set(t.binding.scale for t in _brmd_total_bindings(d))
    names=unique(Iterators.flatten((d.columns,
        (o.logical for o in d.outputs if o.logical !== nothing && !(o.logical in carriers)),
        sort!(collect(keys(labels));by=string))))
    result=NamedTuple[]
    for name in names
        label=get(labels,name,NamedTuple())
        label isa AbstractString && (label=(; meaning=String(label)))
        label isa NamedTuple || throw(ArgumentError("labels[$name] must be text or a notation NamedTuple"))
        push!(result,merge((; name,meaning=string(name),axis=:declared,
            meaning_supplied=haskey(label,:meaning)),_brmd_snapshot(label)))
    end
    result
end

_brmd_block_math(c,key)=brm_description_symbol(c,key)
function _brmd_block_notation(notation,groups,labels,texts)
    result=copy(notation)
    for (index,group) in enumerate(sort!(collect(groups);by=g->string(g.key)))
        supplied=get(labels,group.key,NamedTuple())
        supplied isa AbstractString && (supplied=(;meaning=String(supplied)))
        margins=join((_brmd_path_markdown((m.predictor,m.coefficient)) for m in group.margins),"; ")
        note=merge((;name=group.key,symbol=string(index),axis=:covariance_block,
            meaning=_brmd_text(texts,:covariance_block_meaning;index,margins)),supplied)
        filter!(n->n.name!=group.key,result)
        push!(result,note)
    end
    result
end

function _brmd_hook(c,hooks)
    matches=filter(p -> first(p) === c.callable,hooks)
    length(matches)>1 && throw(ArgumentError("description: duplicate hooks for $(c.callable)"))
    fragment=isempty(matches) ? brm_describe_component(c.callable,c) : last(only(matches))(c)
    isnothing(fragment) || fragment isa BRMDescriptionFragment || throw(ArgumentError("description hook must return BRMDescriptionFragment or nothing"))
    fragment
end

struct _BRMDParts
    roots::Vector{BRMDescriptionComponent}
    constants::Tuple
    priors::Vector{BRMPriorDescription}
    notation::Vector{NamedTuple}
end

function _brmd_model_parts(d, labels, prior_anchors, texts)
    notation=_brmd_notation(d,labels)
    groups=_brmd_ranef_metadata(d)
    notation=_brmd_block_notation(notation,groups,labels,texts)
    notation=_brmd_allocation_notation(d,notation,labels,texts)
    base=_brmd_base_environment(d,notation,texts)
    collections=_brm_collection_axes(d.plan.parent)
    priors=_brmd_priors(base,prior_anchors;groups,
        collections=Set(axis.path for axis in collections))
    model=_brmd_with(base;priors=Tuple(priors))
    members=_brmd_members(model,collections,labels,prior_anchors,texts)
    roots=_brmd_components(model;groups,collections,members)
    # Inventory allocation semantics explicitly; a Gaussian conditional prior
    # alone must never establish coverage of an unexplained hierarchical scale.
    append!(roots,_brmd_allocation_components(model,groups))
    _brmd_finish_parts!(roots,model,priors,notation,groups)
end

function _brmd_finish_parts!(roots,model,priors,notation,groups)
    d = model.descriptor
    for group in groups
        env=_brmd_environment(model,group.key,:random_effect)
        b=group.block
        kwargs=(; group=b.group,id=b.id,n_terms=b.n_terms,n_groups=b.n_groups,
            levels=_brmd_snapshot(b.levels),margins=group.margins,
            correlated=group.correlated,correlation=group.correlation,
            shared=group.shared,noncentered=b.noncentered,by=b.by,
            student_t_nu=_brmd_ranef_student_t_nu(group),
            level_correlation=_brmd_ranef_level_correlation(d,b))
        haskey(group,:total) && (kwargs=merge(kwargs,(;total=(:total_effect,group.total.binding.logical))))
        push!(roots,_brmd_component(env,group.key,:random_effect,nothing,(),kwargs))
    end
    for t in _brmd_total_bindings(d)
        b=t.binding.total
        env=_brmd_environment(model,b.predictor,:total_effect;groups)
        carriers=(b.binding,b.scales,b.population,b.deviations)
        outputs=Tuple((;name=o.name,logical=o.logical,role=o.role,kind=o.kind,
            segments=_brmd_snapshot(o.segments)) for o in d.outputs if o.name in carriers)
        kwargs=(; predictor=b.predictor,group=b.group,
            blocks=Tuple(g.key for g in groups if haskey(g,:total) && g.block.binding===t.name),
            columns=b.columns,population_columns=b.population_columns,A=_brmd_snapshot(b.A),
            location=_brmd_snapshot(b.location),precision=_brmd_snapshot(b.precision),mixture=Tuple(b.mixture))
        isempty(b.group_columns) || (kwargs=merge(kwargs,(; group_columns=b.group_columns)))
        push!(roots,_brmd_component(env,(:total_effect,b.predictor),:total_effect,nothing,(),kwargs;outputs))
    end
    for prior in priors
        prior.distribution isa BRMDescriptionComponent && push!(roots,prior.distribution)
    end
    # Each member has its own prior and notation snapshots. Only the final
    # description includes all members together.
    for c in roots
        haskey(c.provenance,:member) || continue
        append!(priors, (p for p in c.priors if get(p.provenance,:member,nothing) == c.provenance.member))
        append!(notation, c.notation)
    end
    _BRMDParts(roots, model.constants, priors, unique!(notation))
end

"""
    brm_description(d::BRMDescriptor; hooks=(), labels=Dict(), prior_anchors=Dict(), texts=description_texts(), digits=4)
    brm_description(prepared::Union{SBBRMI,GenerativePlan}; ...)

Describe the selected prepared model without fitting or sampling. Per-call hooks
are actual-callable => context -> fragment pairs. `labels` binds logical symbols
and supplied meanings/units. `prior_anchors` maps logical prior tuple IDs to
report links. `texts` selects the language BRM writes in, e.g.
`description_texts(:de)`; the description keeps it for its Markdown and hooks
read it with `brm_description_texts(context)`. Unsupported semantic nodes remain
explicit coverage gaps; an incomplete result is never labeled a complete model
description.

Sentences and equations write a number with `digits` significant digits, and
always with every digit before the decimal point; `digits=nothing` writes all
digits. The center of an `hsgp` domain is rounded to the decimal place of its
half-width instead, and the text says so where that differs. The components,
priors and notation records keep the numbers as they are, and a hook gets the
rounded text from `brm_description_math(context, x)`. The names BRM generated
for the groups of a record collection are written with the members' keys
([`brm_collections`](@ref)).
"""
Base.@nospecializeinfer function brm_description(@nospecialize(d::BRMDescriptor); hooks=(),labels=Dict(),prior_anchors=Dict(),
        texts::BRMDescriptionTexts=_BRMD_EN_TEXTS,digits=_BRMD_DIGITS)
    texts=_brmd_written_with(texts,digits,_brm_shown_names(d.plan.parent))
    parts=_brmd_model_parts(_BRMDStanDescription(d),labels,prior_anchors,texts)
    _brmd_render(d.id,brm_documentation(d),parts,hooks,texts)
end

function _brmd_render(model_id,documentation,parts,hooks,texts)
    (; roots,priors,notation)=parts
    ends=Int[]
    inventory=_brmd_inventory(roots,ends)
    ids=Dict{Tuple,Int}(c.id=>i for (i,c) in enumerate(inventory))
    length(ids)==length(inventory) || error("description: duplicate logical semantic component IDs")
    covered=Set{Tuple}()
    fragments=Dict{Tuple,BRMDescriptionFragment}()
    numbers=Dict{Tuple,Int}()
    for (index,c) in enumerate(inventory)
        fragment=_brmd_hook(c,hooks)
        if isnothing(fragment)
            number=haskey(c.provenance,:member) ? get!(numbers,
                (c.provenance.variant,c.provenance.local_id),index) : index
            rendered=_brmd_render_context(c;provenance=merge(c.provenance,(;description_number=number)))
            fragment=_brmd_builtin_fragment(rendered)
        end
        isnothing(fragment) && continue
        for id in fragment.covers
            position=get(ids,id,0)
            iszero(position) && throw(ArgumentError("description hook claimed nonexistent component $id"))
            index <= position <= ends[index] || throw(ArgumentError("description hook claimed a component outside its subtree: $id"))
            push!(covered,id)
        end
        fragments[c.id]=fragment
    end
    sections,added_notation=_brmd_sections(inventory,fragments,covered,texts)
    sections=map(s->merge(s,(;prose=_brmd_shown_text(texts,s.prose),equations=_brmd_shown_text(texts,s.equations))),sections)
    prose=Tuple(p for section in sections for p in section.prose)
    equations=Tuple(e for section in sections for e in section.equations)
    coverage=BRMDescriptionCoverage[BRMDescriptionCoverage(c.id,c.id in covered ? :covered : :unsupported,
        c.id in covered ? "" : _brmd_text(texts,:coverage_gap;callable=_brmd_gap_name(c),id=c.id),
        c.provenance) for c in inventory]
    diagnostics=Tuple(x.reason for x in coverage if x.status !== :covered)
    BRMDescription(model_id,Tuple(roots),prose,equations,
        Tuple(Iterators.flatten((notation,added_notation))),Tuple(priors),Tuple(coverage),
        diagnostics,isempty(diagnostics),texts,Tuple(sections),
        documentation)
end
brm_description(prepared::Union{SBBRMI,GenerativePlan};kwargs...) =
    brm_description(brm_descriptor(prepared);kwargs...)

function _brmd_family_caption(x::BRMDescriptionComponent)
    coordinates=_brmd_coordinates(x)
    isempty(coordinates) && return "`"*string(_brmd_callable_name(x.callable))*"`"
    _brmd_text(x,:coordinatewise_family;
        families=join(unique("`"*string(_brmd_callable_name(c.callable))*"`" for c in coordinates),", "))
end

_brmd_path_markdown(id::Tuple)=join((part isa Tuple ? "("*_brmd_path_markdown(part)*")" : _brmd_path_markdown(part) for part in id)," / ")
_brmd_path_markdown(part)="`"*replace(string(part),"|"=>"\\|")*"`"
_brmd_prior_id_markdown(id)=_brmd_path_markdown(id)
function _brmd_prior_definition(p,label)
    c=p.distribution
    c isa BRMDescriptionComponent || return (_brmd_number(brm_description_texts(p).digits,p.distribution),)
    definitions=String[]; notes=NamedTuple[]; counter=Ref(0)
    context=_brmd_render_context(c;provenance=merge(c.provenance,
        (;description_expression_scope=label)))
    reduced=_brmd_has_coordinates(c) ? c :
        _brmd_compact_expression(context,c,definitions,notes,counter;root=true)
    support=map(Tuple(pairs(p.support))) do (k,v)
        value=_brmd_compact_expression(context,v,definitions,notes,counter;root=true)
        localcontext=_brmd_render_context(context;notation=(context.notation...,notes...))
        _brmd_assignment_equation(localcontext,_brmd_identifier(k),value)
    end
    localcontext=_brmd_render_context(context;notation=(context.notation...,notes...))
    (_brmd_distribution_math(localcontext,reduced),support...,definitions...)
end

# What a notation entry says beyond its name. `:declared` is the axis of a
# quantity whose axis nobody named.
_brmd_meaning_supplied(n)=get(n,:meaning_supplied,haskey(n,:meaning))
_brmd_axis_known(n)=get(n,:axis,:declared)!==:declared
_brmd_notation_informs(n)=haskey(n,:symbol) || haskey(n,:unit) || _brmd_meaning_supplied(n) || _brmd_axis_known(n)
# An intermediate expression is a part of the quantity whose equation it was
# taken from: its own key is a place in the model's code.
function _brmd_notation_name(t,n)
    owner=get(n,:part_of,nothing)
    isnothing(owner) && return _brmd_path_markdown(n.name)
    id=n.name[2]
    member=length(id)>=3 && first(id)===:member ? id[2:3] : ()
    _brmd_text(t,:expression_part;name=_brmd_path_markdown((member...,owner)))
end
_brmd_rounds(digits,d::BRMDescription)=any(c->_brmd_rounds(digits,c),_brmd_inventory(d.components)) ||
    any(p->_brmd_rounds(digits,p.support) || _brmd_rounds(digits,p.distribution),d.priors)

# A gap is named by its callable; a component without one, by its kind.
_brmd_gap_name(c)=isnothing(c.callable) ? c.kind : _brmd_call_name(c)
# The opening line of an incomplete description: how many components have no
# scientific description, and their distinct names in inventory order.
function _brmd_incomplete_line(description)
    byid=Dict(c.id=>c for c in _brmd_inventory(description.components))
    gaps=[x for x in description.coverage if x.status!==:covered]
    callables=unique(haskey(byid,x.id) ? _brmd_gap_name(byid[x.id]) : :unknown for x in gaps)
    _brmd_text(description,length(gaps)==1 ? :incomplete_description_one : :incomplete_description;
        count=length(gaps),callables=join(("`"*string(f)*"`" for f in callables),", "))
end

"""
    brm_description_markdown(description)

Render deterministic Markdown with display LaTeX, an effective prior table,
notation entries and explicit coverage diagnostics. Each described part's
sentences are followed by its own equations (`description.sections`). An
incomplete description opens by naming how many parts have no description and
their callables. Every prior row owns a model-scoped
anchor; component references link to these targets by default. The table has
a last column for outbound links only when a prior has one. `prior_anchors`
remain additional outbound links. Use `prefix` for repeated model instances.
The page is written in the description's language and with its number of digits
(`texts=` and `digits=` of `brm_description`), and says so once when it rounds
a number. A notation entry needs a symbol, a supplied meaning, a unit or an
axis; `description.notation` lists every quantity.

The page's first heading has level `heading_level`, and all its headings move
with it: pass one more than the level of the heading the page stands under.
"""
function brm_description_markdown(description::BRMDescription;prefix=nothing,heading_level::Integer=2)
    io=IOBuffer()
    t=description.texts
    text(name;values...)=_brmd_text(t,name;values...)
    shown(text)=_brmd_shown_text(t,string(text))
    println(io,description.complete ? text(:complete_description) : _brmd_incomplete_line(description))
    !isnothing(t.digits) && _brmd_rounds(t.digits,description) &&
        println(io,"\n",text(:rounded_numbers;digits=t.digits))
    if !isempty(description.documentation)
        println(io, "\n", _brm_heading(heading_level), " ", text(:authored_documentation), "\n")
        print(io, brm_documentation_markdown(description;heading_level=heading_level+1))
    end
    # Each described part: its sentences, then its own equations.
    for section in description.sections
        for paragraph in section.prose
            println(io,"\n",paragraph)
        end
        for equation in section.equations
            println(io,"\n\$\$\n",equation,"\n\$\$")
        end
    end
    if !isempty(description.priors)
        targets=Dict{String,Tuple}()
        for p in description.priors
            target=brm_description_prior_anchor(p;prefix)
            haskey(targets,target) && throw(ArgumentError(
                "priors $(targets[target]) and $(p.id) share the link target $target"))
            targets[target]=p.id
        end
        # The outbound-link column is there only when some prior has a link.
        linked=any(p->!isnothing(p.anchor),description.priors)
        println(io,"\n",text(:effective_priors),"\n\n| ",text(:logical_parameter_column)," | ",
            text(:distribution_column)," |",linked ? " "*text(:prior_listing_column)*" |" : "",
            "\n| --- | --- |",linked ? " --- |" : "")
        for (index,p) in enumerate(description.priors)
            label=text(:prior_prefix)*string(index)
            family=p.distribution isa BRMDescriptionComponent ? _brmd_family_caption(p.distribution) : text(:declared_prior)
            link=isnothing(p.anchor) ? "" : "["*text(:prior_listing_link)*"]("*replace(p.anchor," "=>"%20")*")"
            println(io,"| <span id=\"",brm_description_prior_anchor(p;prefix),"\"></span>",label," | ",
                text(:prior_definition_reference;family,label)," |",linked ? " "*link*" |" : "")
        end
        println(io,"\n",text(:prior_definitions))
        for (index,p) in enumerate(description.priors)
            label=text(:prior_prefix)*string(index)
            println(io,"\n**",label,".** ",text(:prior_logical_parameter;id=shown(_brmd_prior_id_markdown(p.id))))
            for equation in _brmd_shown_text(t,_brmd_prior_definition(p,label))
                println(io,"\n\$\$\n",equation,"\n\$\$")
            end
        end
        prior_keys=Dict(p.id=>text(:prior_prefix)*string(index) for (index,p) in enumerate(description.priors))
        seen=Set{Tuple}()
        links=Tuple(c=>brm_description_prior_references(c) for c in description.components
            if c.provenance.declaration!==:prior)
        any(p->!isempty(last(p)),links) && println(io,"\n",text(:component_prior_references),"\n\n| ",
            text(:component_column)," | ",text(:effective_priors_column)," |\n| --- | --- |")
        component_ids=Tuple{Int,Tuple}[]
        for (c,ids) in links
            isempty(ids) && continue
            ids in seen && continue
            push!(seen,ids)
            index=length(component_ids)+1
            push!(component_ids,(index,c.id))
            references=join(("["*prior_keys[id]*"](#"*
                brm_description_prior_anchor(description,id;prefix)*")" for id in ids),", ")
            println(io,"| ",text(:component_prefix),index," | ",references," |")
        end
        if !isempty(component_ids)
            println(io,"\n",text(:component_reference_keys))
            for (index,id) in component_ids
                println(io,"\n**",text(:component_prefix),index,".** ",shown(_brmd_path_markdown(id)),".")
            end
        end
    end
    notation=filter(_brmd_notation_informs,collect(description.notation))
    if !isempty(notation)
        println(io,"\n",text(:notation))
        for (index,n) in enumerate(notation)
            println(io,"\n**",text(:notation_prefix),index,".** ",text(:quantity;name=shown(_brmd_notation_name(t,n))))
            haskey(n,:symbol) && println(io,"\n",text(:symbol;symbol=shown(n.symbol)))
            _brmd_meaning_supplied(n) && println(io,"\n",text(:meaning;meaning=shown(n.meaning)))
            _brmd_axis_known(n) && println(io,"\n",text(:axis;axis=_brmd_path_markdown(n.axis)))
            haskey(n,:unit) && println(io,"\n",text(:supplied_unit;unit=n.unit))
        end
    end
    if !description.complete
        println(io,"\n",text(:coverage_gaps))
        for diagnostic in description.diagnostics
            println(io,"\n- ",shown(diagnostic))
        end
    end
    String(take!(io))
end
