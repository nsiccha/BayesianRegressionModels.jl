# generated_names.jl — the names of the columns BRM computes for formula terms.
#
# A transform of one column is named after both (`zscale(age)` is `zscale_age`).
# A term over an expression spells the expression in words: `zscale(log(w))` is
# `zscale_log_w`, `w / 10` is `w_div_10`. The name is a coefficient label, the
# address of its prior, a replay key and an identifier in both emitted programs.
# So it is read off the formula alone: the same on every Julia build, in every
# process and for every data set, and never dependent on the rest of the model
# (user decision `07y2wc6`). A hash of the function object is none of these: it
# is an object id, which moves with the Julia build, with a package's compiled
# image and, for a function of a module defined at run time, with the process.
#
# Words leave out parentheses, so two expressions can share a spelling
# (`log(w / 10 + 1)` and `log(w) / 10 + 1`), and a data column can already hold
# the name. Neither gets a number or a digest, which would make a name depend on
# its neighbours: both backends refuse the model and name what to rename.

# Operators are spelled between their operands. A function named by a word,
# `÷` (`div`) and `%` (`rem`) included, is spelled before its arguments.
const _BRM_OPERATOR_WORDS = Dict{Symbol,String}(
    :(+) => "plus", :(-) => "minus", :(*) => "times", :(/) => "div", :(^) => "pow",
    :(\) => "ldiv", :(//) => "over", :(==) => "eq", :(!=) => "ne", :(===) => "is",
    :(<) => "lt", :(>) => "gt", :(<=) => "le", :(>=) => "ge",
    :(&) => "and", :(|) => "or", :(!) => "not", :(:) => "to")

# The function a call node applies, without the wrapper that records how the
# formula wrote the call.
_brm_named_callable(f) = f
_brm_named_callable(f::Union{_BRMBroadcastCall,_BRMJuliaCall,Base.BroadcastFunction}) =
    _brm_named_callable(f.f)

# A name whose characters an emitted program accepts is kept as it is. Any run of
# other characters becomes one underscore, and none is left at either end.
function _brm_name_text(text)
    text = string(text)
    occursin(r"^[\p{L}\p{N}_]+$", text) && return text
    String(strip(replace(text, r"[^\p{L}\p{N}_]+" => "_"), '_'))
end

# Eight characters of SHA-256 for a part that has no name of its own. Not
# `hash`, whose values for strings and numbers changed in Julia 1.13.
_brm_name_code(x) = first(_brm_value_digest(_brm_stable_value(x)), 8)

_brm_callable_words(f::Type) = _brm_name_text(nameof(f))
function _brm_callable_words(f::Function)
    # A function type is hidden (`#log`); a callable struct's is not.
    own = startswith(String(typeof(f).name.name), '#') ? String(nameof(f)) : "#"
    '#' in own && return "function_" * _brm_name_code(f)
    text = _brm_name_text(own)
    # An operator without a word is spelled by its characters' code points.
    isempty(text) ? join(("u" * string(codepoint(c); base=16) for c in own), "_") : text
end
_brm_callable_words(f) = _brm_name_text(nameof(typeof(f))) * "_" * _brm_name_code(f)

_brm_expression_words(x::NamedColumn) = _brm_name_text(name(x))
_brm_expression_words(x::Union{Symbol,AbstractString,AbstractChar}) = _brm_name_text(x)
_brm_expression_words(x::Real) = _brm_name_text(replace(string(x), "-" => "m"))
_brm_expression_words(::Colon) = "all"
_brm_expression_words(x::QuoteNode) = _brm_expression_words(x.value)
_brm_expression_words(x::Tuple) = join(map(_brm_expression_words, x), "_")
_brm_expression_words(x) = "value_" * _brm_name_code(x)
function _brm_expression_words(x::ExprColumn)
    f = _brm_named_callable(getf(x))
    parts = String[_brm_expression_words(arg) for arg in getargs(x)]
    keywords = String[string(key, "_", _brm_expression_words(value))
        for (key, value) in pairs(getkwargs(x))]
    word = f isa Function ? get(_BRM_OPERATOR_WORDS, nameof(f), nothing) : nothing
    if f === getindex || f === getproperty
        join([parts; keywords], "_")
    elseif isnothing(word)
        join([_brm_callable_words(f); parts; keywords], "_")
    elseif length(parts) == 1
        string(word, "_", only(parts))
    else
        join(parts, "_$(word)_")
    end
end

# A name starts with a letter in Stan and in Julia: `1 / w` is `expr_1_div_w`.
_brm_generated_symbol(text::AbstractString) =
    Symbol(isempty(text) || isdigit(first(text)) ? "expr_" * text : text)

# The column of a transform or of an offset: `zscale_age`, `zscale_log_w`.
_brm_wrapper_col_name(prefix::Symbol, inner::NamedColumn) = Symbol(prefix, :_, name(inner))
_brm_wrapper_col_name(prefix::Symbol, inner) =
    _brm_generated_symbol(string(prefix, "_", _brm_expression_words(inner)))

# The column of a term that is a data expression itself: `log_w`, `w_div_10`.
_brm_expression_col_name(term) = _brm_generated_symbol(_brm_expression_words(term))

# `standardize(age)[subject]` -> `standardize_age_subject`, `age[subject]` ->
# `age_subject`: the index keeps the row-level column apart from a transform of
# the same field on its own axis (`standardize_age`).
_brm_indexed_col_name(kind, inner, index) = _brm_generated_symbol(string(
    isnothing(kind) ? _brm_indexed_name(inner) : _brm_wrapper_col_name(kind, inner),
    "_", _brm_indexed_name(index)))
_brm_indexed_name(x::NamedColumn) = name(x)
_brm_indexed_name(x) = Symbol(_brm_expression_words(x))

# What a term computes, to tell two terms of one name apart within a model. It
# describes the formula, not its current data values, and compares by `isequal`
# in one process: it is never stored or hashed.
_brm_term_key(x::NamedColumn) = (:column, name(x))
_brm_term_key(x::ExprColumn) = (:call, _brm_callable_key(getf(x)),
    map(_brm_term_key, getargs(x)), map(_brm_term_key, getkwargs(x)))
_brm_term_key(x::_BRMIndexedSource) = (:indexed, _brm_term_key(x.value), _brm_term_key(x.index))
_brm_term_key(x) = x
_brm_callable_key(f) = f
_brm_callable_key(f::_BRMBroadcastCall) = (:dotted, _brm_callable_key(f.f))
_brm_callable_key(f::_BRMJuliaCall) = (:whole, _brm_callable_key(f.f))

# The kinds of preprocessing record whose column carries a name from this file.
const _BRM_GENERATED_KINDS = (:protect, :center, :zscale, :standardize)

# A recorded term as the formula writes it.
_brm_generated_term(kind::Symbol, raw_ref) =
    kind === :protect ? string(raw_ref) : "$kind($raw_ref)"
_brm_generated_term(kind::Symbol, x::_BRMIndexedSource) = "$kind($(x.value))[$(x.index)]"

_brm_generated_name_taken(prefix, label, term) = error(
    "$prefix: the formula term `$term` computes a column named `$label`, but the model " *
    "already uses `$label` for a data column or a declaration; rename that one")
_brm_generated_name_taken(prefix, label) = error(
    "$prefix: a formula term computes a column named `$label`, but the model already uses " *
    "`$label` for an assignment; rename the assignment")
_brm_generated_name_shared(prefix, label, term) = error(
    "$prefix: the formula term `$term` would be named `$label`, as another term of this " *
    "model that computes something else already is. Write one of the two on a line of " *
    "its own, `a = ...`, and use `a` in the formula")
