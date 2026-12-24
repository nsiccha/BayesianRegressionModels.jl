# Products of columns in a formula: what `x & g` and `g & h` mean, as in R.
#
# How a product codes its factors depends on the formula's other terms. It is
# settled once, on the bound model (`_brm_resolve_products`), and each `&` term
# holds its coding (`_BRMProductCoding`). Both back ends, the coefficient labels,
# the priors, the descriptions and a replay read it there and decide nothing again.

"""
    _BRMProductCoding(every_level, settled)

How a term `x & g` or `g & h` codes its factors: those in `every_level` have a
coefficient for every level, the others contrasts with the first level. A term
without a coding has contrasts alone. `settled` marks a term that left its formula
(`(x + x & g || s)` is one block per term) and keeps the coding it had there.
"""
struct _BRMProductCoding
    every_level::Tuple{Vararg{Symbol}}
    settled::Bool
end
const _BRM_CONTRAST_CODING = _BRMProductCoding((), false)

_brm_is_product(@nospecialize(_term)) = false
_brm_is_product(@nospecialize(term::ExprColumn)) = getf(term) === (&)
_brm_product_coding(term) =
    get(getkwargs(term), :coding, _BRM_CONTRAST_CODING)::_BRMProductCoding
_brm_coded_product(term, coding::_BRMProductCoding) = coding == _BRM_CONTRAST_CODING ?
    ExprColumn(&, getargs(term)...) : ExprColumn(&, getargs(term)...; coding)
_brm_settled_product(term) = _brm_is_product(term) ? _brm_coded_product(term,
    _BRMProductCoding(_brm_product_coding(term).every_level, true)) : term

# The column a categorical operand reads (`g` for `g` and for `factor(g; …)`), else
# `nothing`; and whether `coding` gives that operand every level.
_brm_categorical_source(operand) = isnothing(_brm_categorical_term_block(operand)) ? nothing :
    operand isa NamedColumn ? name(operand) : name(only(getargs(operand)))
_brm_codes_every_level(coding::_BRMProductCoding, operand) =
    _brm_categorical_source(operand) in coding.every_level

# One term of a formula as the list of the columns it multiplies.
_brm_term_factors(term) = _brm_is_product(term) ?
    reduce(vcat, map(_brm_term_factors, collect(Any, getargs(term)))) : Any[term]
_brm_operand_name(operand::NamedColumn) = string(name(operand))
_brm_operand_name(operand::ExprColumn) = string(getf(operand), "(",
    join(map(_brm_operand_name, getargs(operand)), ","), ";",
    join(("$key=$(repr(value))" for (key, value) in pairs(getkwargs(operand))), ","), ")")
_brm_operand_name(operand) = repr(operand)

# The subsets of `1:n` with `k` members, in order.
_brm_subsets(n::Int, k::Int) = k == 0 ? [Int[]] : k > n ? Vector{Int}[] :
    [[first; rest .+ first] for first in 1:n for rest in _brm_subsets(n - first, k - 1)]

# ---- the coding of `x & g` and `g & h` --------------------------------------
#
# R codes a factor `v` of a term by contrasts when the formula has the term
# without `v`, and by all its levels otherwise. In terms of what is estimated: a
# product of the factors `K` on the continuous columns `C` holds the effect of
# every set of factors between `K` less `D` and `K`, for the set `D` of its
# factors with every level. `1` (or `x`, for the products of `x`) is the effect of
# no factor. The terms are read by the number of their factors, then in formula
# order, and a factor needs every level exactly when no earlier term holds the
# effect without it: `1 + g + h + g & h` has contrasts of both, `1 + g + g & h`
# contrasts of `h` in each level of `g`, `0 + g & h` one coefficient per
# combination, and `x & g + x & h` one slope per level of `g` and contrasts of
# `h`. `1 + g & h` would hold the intercept twice, and is refused.
#
# The rule asks what the formula says, never the data, so a replay's levels do
# not change it.

# The value of a name computed from data alone, in `Some`, else `nothing`: a data
# field, a response the model observes, or an assignment or constant of those.
function _brm_data_name_value(x::NamedColumn)
    backing = parent(x)
    backing isa DataColumn && return Some(parent(backing))
    observed = _brm_observed_column(backing)
    observed === nothing || return Some(parent(observed))
    backing isa ExprColumn{typeof(assign)} || return nothing
    rhs = last(getargs(backing, 2))
    rhs isa ExprColumn{typeof(constant)} && return first(getargs(rhs)).outcome
    value = _brm_data_assignment!(_BRMDataAssignments("@brm"), name(x), rhs)
    value === nothing ? nothing : Some(value)
end
# A term with such names as the data columns a backend reads there, so that the
# rule sees which of them are factors.
_brm_data_view(@nospecialize(x)) = x
function _brm_data_view(x::NamedColumn)
    parent(x) isa DataColumn && return x
    value = _brm_data_name_value(x)
    value isa Some && something(value) isa AbstractVector ?
        NamedColumn(name(x), DataColumn(something(value))) : x
end
_brm_data_view(x::ExprColumn) = _brm_is_product(x) || getf(x) === factor ?
    _brm_respelled(x, map(_brm_data_view, getargs(x))...; getkwargs(x)...) : x

function _brm_term_effects(term)
    operands = _brm_term_factors(term)
    sources = map(_brm_categorical_source, operands)
    (; continuous=sort!(String[_brm_operand_name(o)
           for (o, source) in zip(operands, sources) if isnothing(source)]),
       factors=sort!(unique(Symbol[source for source in sources if !isnothing(source)])))
end

# `summands` with the coding of each `&` term; `located` when an ordinal
# response's thresholds are the predictor's intercept.
function _brm_code_products(summands; located::Bool=false)
    any(_brm_is_product, summands) || return summands
    terms = map(_brm_data_view, summands)
    # The effects held so far, each with the term that holds it, by continuous
    # columns. The intercept is the effect of no factor on no column.
    held = Dict{Vector{String},Vector{Pair{Vector{Symbol},Any}}}()
    hold!(continuous, effects, by) = append!(
        get!(() -> Pair{Vector{Symbol},Any}[], held, continuous), [e => by for e in effects])
    (located || any(x -> x isa Number && isone(x), summands)) &&
        hold!(String[], [Symbol[]], located ? nothing : 1)
    cell_means = _brm_cellmeans_term_flags(terms; implicit_intercept=located)
    codings = Dict{Int,_BRMProductCoding}()
    entries = [(; index, _brm_term_effects(x)...) for (index, x) in enumerate(terms)
        if !(x isa Number) && !_brm_is_grouped_term(x)]
    for (; index, continuous, factors) in sort!(entries; by=e -> length(e.factors), alg=MergeSort)
        term = terms[index]
        if !_brm_is_product(term)
            hold!(continuous, isempty(factors) ? [Symbol[]] :
                cell_means[index] ? [Symbol[], factors] : [factors], term)
            continue
        end
        earlier = get(held, continuous, Pair{Vector{Symbol},Any}[])
        contrasts = Set(_brm_categorical_source(o) for o in _brm_term_factors(term)
                        if _brm_requests_treatment_coding(o))
        every = Symbol[v for v in factors
            if !(v in contrasts) && !any(==(setdiff(factors, (v,))) ∘ first, earlier)]
        holds = [sort!(vcat(setdiff(factors, every), every[chosen]))
                 for n in 0:length(every) for chosen in _brm_subsets(length(every), n)]
        twice = unique(Any[by for (effect, by) in earlier if effect in holds])
        isempty(every) || isempty(twice) ||
            _brm_refuse_redundant_product(term, twice, first.(earlier))
        hold!(continuous, holds, term)
        isempty(every) || (codings[index] = _BRMProductCoding(Tuple(every), false))
    end
    Any[_brm_is_product(x) && !_brm_product_coding(x).settled ?
        _brm_coded_product(x, get(codings, index, _BRM_CONTRAST_CODING)) : x
        for (index, x) in enumerate(summands)]
end

# `term` has every level of its factors beside terms that hold a part of them
# already: `twice`, with `nothing` for an ordinal response's thresholds. `held` are
# the effects those terms and their like hold.
function _brm_refuse_redundant_product(term, twice, held)
    shown(x) = sprint(_show_bare, x)
    spelled, operands = shown(term), _brm_term_factors(term)
    factors = [o for o in operands if !isnothing(_brm_categorical_source(o))]
    columns = [o for o in operands if isnothing(_brm_categorical_source(o))]
    sources = map(_brm_categorical_source, factors)
    # The smaller products of the same columns that the formula lacks.
    lacking = [join((shown(o) for o in operands if o in columns || o in factors[chosen]), " & ")
        for n in 1:length(factors)-1 for chosen in _brm_subsets(length(factors), n)
        if !(sort(sources[chosen]) in held)]
    located = any(isnothing, twice)
    beside = [isnothing(x) ? "the thresholds, which are the intercept" : "`$(shown(x))`"
              for x in twice]
    contrasts = join([[shown(x) for x in twice if !isnothing(x)]; lacking; spelled], " + ")
    alone = (isempty(columns) ? "0 + " : "") * spelled
    error("@brm: `$spelled` beside $(join(beside, " and ")) has a coefficient too many: the " *
        "combinations of $(join(("`$(shown(f))`" for f in factors), " and ")) already add up " *
        "to $(length(twice) == 1 ? "it" : "them"). Write " *
        (located ? "" : "`$alone` for one coefficient per combination, or ") *
        "`$contrasts` for the differences from the first levels.")
end

# ---- the pass over a model --------------------------------------------------

# The summands of a formula as written, `0` included.
_brm_summands(@nospecialize(x)) = _brm_summands!(Any[], x)
_brm_summands!(out, @nospecialize(x)) =
    x isa ExprColumn && getf(x) === (+) && isempty(getkwargs(x)) ?
    foldl(_brm_summands!, getargs(x); init=out) : push!(out, x)
_brm_formula_sum(terms) = length(terms) == 1 ? only(terms) : ExprColumn(+, terms...)

_brm_holds_product(@nospecialize(_x)) = false
_brm_holds_product(@nospecialize(x::ExprColumn)) = _brm_is_product(x) ||
    _brm_is_grouped_term(x) && any(_brm_holds_product, _brm_summands(first(getargs(x))))

# The formula `rhs` of the predictor `target` with its products resolved; `rhs`
# itself when it has none.
function _brm_resolve_formula_products(@nospecialize(rhs), target::Symbol; located::Bool=false)
    summands = _brm_summands(rhs)
    any(_brm_holds_product, summands) || return rhs
    _brm_formula_sum(_brm_code_products(_brm_code_group_products(summands, target); located))
end

# The products inside `(… | g)`. The effects of one predictor in one `|ID|` block
# are coded together, however many terms spell them; every other group term has a
# coding of its own.
function _brm_code_group_products(summands, target::Symbol)
    out = collect(Any, summands)
    blocks = OrderedCollections.OrderedDict{Any,Vector{Int}}()
    for (index, x) in enumerate(summands)
        _brm_is_grouped_term(x) || continue
        declaration = _brm_group_declaration(target, x)
        key = isnothing(declaration.id) ? index :
            (declaration.id, _sb_group_key(declaration.descriptor))
        push!(get!(() -> Int[], blocks, key), index)
    end
    for indices in values(blocks)
        effects = [_brm_summands(first(getargs(summands[i]))) for i in indices]
        any(e -> any(_brm_is_product, e), effects) || continue
        coded = _brm_code_products(reduce(vcat, effects))
        stop = cumsum(length.(effects))
        for (i, last, n) in zip(indices, stop, length.(effects))
            term = summands[i]
            out[i] = _brm_respelled(term, _brm_formula_sum(coded[last-n+1:last]),
                Base.tail(getargs(term))...; getkwargs(term)...)
        end
    end
    out
end

struct _BRMProductResolution <: _BRMRebindPass
    located::Set{Symbol}
    rebuilt::_BRMRebuiltDeclarations
end
_brm_rebind_value(x::NamedColumn, pass::_BRMProductResolution) =
    parent(x) isa Union{DataColumn,MissingColumn} ? x :
    _brm_rebuild_declaration(x, pass, pass.rebuilt)
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_BRMProductResolution) = x
function _brm_rebind_value(x::ExprColumn{typeof(~)}, pass::_BRMProductResolution)
    lhs, rhs = getargs(x, 2)
    rebound = _brm_rebind_value(rhs, pass)
    if _brm_operation_role(x) === :predictor
        predictor = _peel_lp_lhs(lhs)
        target = isnothing(predictor) ? :hyper : last(predictor)
        rebound = _brm_resolve_formula_products(rebound, target; located=target in pass.located)
    end
    ExprColumn(~, lhs, rebound; getkwargs(x)...)
end

"""
    _brm_resolve_products(brmi::BRMI) -> BRMI

Settle what the products in every formula of `brmi` mean, as in R: each `&` term
holds the coding its formula leaves it (`_BRMProductCoding`). A model without
products is returned as it is, and resolving a model again changes nothing.
"""
Base.@nospecializeinfer function _brm_resolve_products(@nospecialize(brmi::BRMI))
    any(_brm_operation_entries(brmi)) do (_, op)
        op isa NamedColumn && parent(op) isa ExprColumn{typeof(~)} &&
            any(_brm_holds_product, _brm_summands(last(getargs(parent(op), 2))))
    end || return brmi
    _brm_rebind_brmi(brmi, _BRMProductResolution(
        _brm_threshold_located_predictors(brmi), _BRMRebuiltDeclarations()))
end
