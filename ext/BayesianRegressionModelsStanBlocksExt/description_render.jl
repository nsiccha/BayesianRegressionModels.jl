# Moved from src/description_render.jl: the definitions that use StanBlocks.

_brmd_call_math(::typeof(StanBlocks.stan.builtin.dims),args,_kwargs,c) =
    "\\operatorname{"*_brmd_text(c,:math_shape)*"}\\left("*only(args)*"\\right)"

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.dims),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:shape_vector),),covers=(c.id,))

_brmd_call_math(::typeof(StanBlocks.stan.builtin.to_vector),args,_kwargs,c) =
    "\\operatorname{vec}_{\\mathrm{"*_brmd_text(c,:math_column_major)*"}}\\left("*only(args)*"\\right)"

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.to_vector),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:vector_conversion),),covers=(c.id,))

function _brmd_call_math(::typeof(StanBlocks.stan.builtin.to_matrix),args,_kwargs,c)
    length(args)==1 && return "\\operatorname{"*_brmd_text(c,:math_matrix)*"}\\left("*only(args)*"\\right)"
    order=length(args)==3 ? "\\mathrm{"*_brmd_text(c,:math_column_major)*"}" :
        last(args)=="0" ? "\\mathrm{"*_brmd_text(c,:math_row_major)*"}" :
        "\\mathrm{"*_brmd_text(c,:math_order)*"}("*last(args)*")"
    "\\operatorname{"*_brmd_text(c,:math_reshape)*"}_{"*args[2]*"\\times "*args[3]*","*order*"}\\left("*first(args)*"\\right)"
end

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.to_matrix),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:matrix_conversion),),covers=(c.id,))

# StanBlocks' `reshape(v, m, n)` fills an m×n matrix column by column, as
# `to_matrix(v, m, n)` does.
_brmd_call_math(::typeof(StanBlocks.stan.builtin.reshape),args,kwargs,c) = length(args)==3 ?
    _brmd_call_math(StanBlocks.stan.builtin.to_matrix,args,kwargs,c) :
    "\\operatorname{"*_brmd_text(c,:math_reshape)*"}\\left("*join(args,",")*"\\right)"

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.reshape),c)=length(c.arguments)==3 ?
    BRMDescriptionFragment(prose=(_brmd_text(c,:matrix_reshape),),covers=(c.id,)) : nothing

# Julia's `reshape(v, m, n)` in a model statement fills column by column too.
_brmd_call_math(::typeof(Base.reshape),args,kwargs,c) =
    _brmd_call_math(StanBlocks.stan.builtin.reshape,args,kwargs,c)

_brmd_builtin_call(::typeof(Base.reshape),c) =
    _brmd_builtin_call(StanBlocks.stan.builtin.reshape,c)

function _brmd_call_math(::typeof(StanBlocks.stan.builtin.rep_matrix),args,_kwargs,_c)
    length(args)==3 && return first(args)*"\\,\\mathbf1_{"*args[2]*"\\times "*args[3]*"}"
    "\\operatorname{rep}_{\\mathrm{matrix}}\\left("*join(args,",")*"\\right)"
end

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.rep_matrix),c)=BRMDescriptionFragment(
    prose=(_brmd_text(c,:matrix_replication),),covers=(c.id,))

_brmd_reads_array(::Union{typeof(StanBlocks.stan.builtin.dims),
    typeof(StanBlocks.stan.builtin.to_vector),typeof(StanBlocks.stan.builtin.to_matrix),
    typeof(StanBlocks.stan.builtin.reshape),typeof(StanBlocks.stan.builtin.rep_vector),
    typeof(StanBlocks.stan.builtin.rep_matrix)}) = true

_brmd_callable_name(f::Union{StanBlocks.ValueUDF,StanBlocks.ValueFamily}) = f.label

brm_description_math(_c::BRMDescriptionContext,x::Union{Function,Type,StanBlocks.ValueUDF,StanBlocks.ValueFamily,StanBlocks.SlicModel}) =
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
    if x.callable===StanBlocks.stan.builtin.maybe_index
        value=first(x.arguments)
        (value isa Number || value isa BRMDescriptionReference && value.axis===:scalar) &&
            return brm_description_math(c,value)
    end
    _brmd_predicate(x) && return "\\mathbf 1\\{"*_brmd_proposition_math(c,x)*"\\}"
    args = map(a -> brm_description_math(c,a), x.arguments)
    _brmd_applied_math(x.callable,args,x.keywords,c)
end

_brmd_call_math(::typeof(StanBlocks.stan.builtin.inv_logit),args,_kwargs,_c) =
    "\\frac{1}{1+\\exp\\left(-"*only(args)*"\\right)}"

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.inv_logit),c)=BRMDescriptionFragment(covers=(c.id,))

# Stan's `logit` is the same log-odds as LogExpFunctions' `logit`.
_brmd_call_math(::typeof(StanBlocks.stan.builtin.logit),args,kwargs,c) =
    _brmd_call_math(logit,args,kwargs,c)
_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.logit),c)=BRMDescriptionFragment(covers=(c.id,))

# The standard normal CDF Phi and its inverse, by their StatsFuns and Stan names.
for (fs,op) in (((StatsFuns.normcdf,StanBlocks.stan.builtin.Phi),"\\Phi"),
        ((StatsFuns.norminvcdf,StanBlocks.stan.builtin.inv_Phi),"\\Phi^{-1}"))
    f=last(fs)
    @eval _brmd_call_math(::$(typeof(f)),args,_kwargs,_c) =
        $op*"\\left("*only(args)*"\\right)"
    for f in fs
        @eval _brmd_builtin_call(::$(typeof(f)),c)=BRMDescriptionFragment(covers=(c.id,))
    end
end
# The StatsFuns names also have location-scale forms: `normcdf(mu, sigma, x)` is
# Phi((x - mu) / sigma) and `norminvcdf(mu, sigma, p)` is mu + sigma Phi^{-1}(p).
_brmd_call_math(::typeof(StatsFuns.normcdf),args,_kwargs,_c) = length(args)==3 ?
    "\\Phi\\left(\\frac{"*args[3]*"-"*args[1]*"}{"*args[2]*"}\\right)" :
    "\\Phi\\left("*only(args)*"\\right)"
_brmd_call_math(::typeof(StatsFuns.norminvcdf),args,_kwargs,_c) = length(args)==3 ?
    "\\left("*args[1]*"+"*args[2]*"\\,\\Phi^{-1}\\left("*args[3]*"\\right)\\right)" :
    "\\Phi^{-1}\\left("*only(args)*"\\right)"

for f in (StanBlocks.stan.builtin.max,StanBlocks.stan.builtin.min)
    op=f===StanBlocks.stan.builtin.max ? "max" : "min"
    @eval _brmd_call_math(::$(typeof(f)),args,_kwargs,_c) =
        "\\operatorname{"*$op*"}\\left("*join(args,",")*"\\right)"
    @eval _brmd_builtin_call(::$(typeof(f)),c)=BRMDescriptionFragment(
        prose=(_brmd_text(c,:extremum;op=$op),),covers=(c.id,))
end

_brmd_law(::typeof(StanBlocks.stan.builtin.dummy)) = :allocation_only

# These are exact producer-owned StanBlocks bindings, never a name heuristic
# applied to arbitrary user callables.
for (name,law) in ((:normal,:normal_sd),(:std_normal,:standard_normal),
        (:exponential,:exponential_rate),(:lognormal,:lognormal_sd),
        (:gamma,:gamma_rate),(:beta,:beta),(:cauchy,:cauchy),(:student_t,:student_t_location_scale),
        (:bernoulli,:bernoulli),(:bernoulli_logit,:bernoulli_logit),
        (:binomial,:binomial),(:binomial_logit,:binomial_logit),(:poisson,:poisson),
        (:neg_binomial_2,:negative_binomial_mean),
        (:dirichlet,:dirichlet),(:lkj_corr_cholesky,:lkj),(:weibull,:weibull),(:uniform,:uniform),(:inv_gamma,:inverse_gamma),
        (:multi_normal_cholesky,:mvnormal_cholesky))
    if isdefined(StanBlocks.stan.builtin,name)
        f=getfield(StanBlocks.stan.builtin,name)
        @eval _brmd_law(::$(typeof(f))) = $(QuoteNode(law))
    end
end

function _brmd_coordinate_math(c,x,coordinates)
    support=x.callable isa StanBlocks.ValueFamily ? x.callable.support :
        _brmd_shared_bounds(coordinate.keywords for coordinate in coordinates)
    parts=map(coordinates) do coordinate
        law=_brmd_distribution_math(c,coordinate)
        lower=get(coordinate.keywords,:lower,nothing); upper=get(coordinate.keywords,:upper,nothing)
        lower==get(support,:lower,nothing) && upper==get(support,:upper,nothing) && return law
        law*"\\ \\text{"*_brmd_text(c,:math_on)*"}\\ ["*(isnothing(lower) ? "-\\infty" : brm_description_math(c,lower))*","*
            (isnothing(upper) ? "\\infty" : brm_description_math(c,upper))*"]"
    end
    length(parts)==1 ? only(parts) : "\\left["*join(parts,";\\ ")*"\\right]"
end

_brmd_builtin_call(::StanBlocks.SlicModel,c)=BRMDescriptionFragment(covers=(c.id,))

# Only BRM-generated vector priors decompose; other value families stay gaps.
_brmd_builtin_call(::StanBlocks.ValueFamily,c)=isempty(_brmd_coordinates(c)) ? nothing :
    _brmd_coordinatewise_fragment(c)

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.truncated),c) =
    _brmd_truncation_fragment(c,_brmd_bounds_math(c,false)...)

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.censored),c) =
    _brmd_censoring_fragment(c,_brmd_bounds_math(c,false)...)

# StanBlocks' combinators inside a cell: `weighted(family, w, args...)` and
# `interval_censored(family, lower, upper, args...)`, or the same with a family
# call in place of the token and its arguments (StanBlocks `lpxf_builtin.jl`).
_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.weighted),c) =
    length(c.arguments)<2 ? nothing : _brmd_weight_fragment(c,brm_description_math(c,c.arguments[2]))

function _brmd_builtin_call(::typeof(StanBlocks.stan.builtin.interval_censored),c)
    length(c.arguments)<3 && return nothing
    lower,upper=map(a->brm_description_math(c,a),c.arguments[2:3])
    BRMDescriptionFragment(prose=(_brmd_text(c,:interval_censored_cell),),
        equations=("\\mathcal L=F("*upper*")-F("*lower*")",),covers=(c.id,))
end

function _brmd_builtin_call(::typeof(StanBlocks.stan.builtin.maybe_index),c)
    BRMDescriptionFragment(prose=(_brmd_text(c,:imputation_split),),covers=(c.id,))
end

function _brmd_call_math(::typeof(StanBlocks.stan.builtin.maybe_index),args,_kwargs,c)
    "\\operatorname{"*_brmd_text(c,:math_select)*"}_{\\mathrm{"*_brmd_text(c,:math_scalar_vector)*"}}\\left("*join(args,",")*"\\right)"
end

function _brmd_call_math(::typeof(StanBlocks.stan.builtin.rep_vector),args,_kwargs,_c)
    first(args)*"\\,\\mathbf1_{"*args[2]*"}"
end

_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.rep_vector),c)=BRMDescriptionFragment(covers=(c.id,))

# The share coordinates of `mi(x)::shares(total, rows)` (cell_total_coordinates.jl),
# the one `flat()` declaration BRM emits: the observed residuals carry their law.
_brmd_builtin_call(::typeof(StanBlocks.stan.builtin.flat),c) = BRMDescriptionFragment(
    prose=(_brmd_text(c,:flat_shares),),covers=(c.id,))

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
    rhs.kind===:call && !(rhs.callable in (+,-,*,/,^,exp,log,sqrt,logistic,logit,
        StanBlocks.stan.builtin.inv_logit,StanBlocks.stan.builtin.logit)) &&
        _brmd_law(rhs.callable)===nothing || return ordinary
    _brmd_call_equation(c,lhs,rhs,"=")
end
