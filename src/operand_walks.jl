# Walking the operands of an expression.
#
# An expression node (`ExprColumn`, `_BRMPreparedExpr`) keeps its arguments in a
# tuple and its keywords in a named tuple. The type of that tuple differs for
# nearly every expression a model writes: `(a + b, 2)` and `(a, 2.0)` are two
# types. `map`, `foreach`, `any`, `all`, `first`, `Base.tail` and a generator
# over such a tuple are compiled again for each of those types, and so is every
# function that receives an operand as a specialized argument. A model with a
# few hundred expressions then spends minutes compiling its plan, although
# planning itself runs in under a second.
#
# A function that walks expressions therefore
#
# - takes the node as `@nospecialize`, so that it is compiled once and not once
#   per callable, and
# - reads the operands through `_brm_operands`, a `Vector{Any}`. A loop, a
#   comprehension, `any` or `all` over that vector is compiled once.
#
# `_brm_map_operands` rebuilds a tuple or a named tuple for a new node.
#
# The same holds for the statements of a model. A prepared model and a value
# plan keep their parameters, predictors, assignments and observations in
# tuples with one element type per statement. Such a tuple's type belongs to
# one model, and compiling anything for it takes time that grows with the
# square of the number of statements: over a second per loop at 300
# assignments. Planning loops over `_brm_statements`.
#
# `test/rk_planning_specialization.jl` builds models that differ in their
# expressions and in their size, and fails when planning compiles again for
# them.

"""
    _brm_operands(operands) -> Vector{Any}

The elements of a tuple, or the values of a named tuple, in order.
"""
_brm_operands(@nospecialize(operands::Union{Tuple,NamedTuple})) = Any[operands...]

"""
    _brm_statements(statements)

The statements of a model to loop over: a tuple's elements as a `Vector{Any}`,
and any other collection as it is.
"""
_brm_statements(@nospecialize(statements::Tuple)) = _brm_operands(statements)
_brm_statements(statements) = statements

"""
Whether `f` is one of `functions`. `f in functions` would be compiled for every
function asked about.
"""
function _brm_is_one_of(@nospecialize(f), functions::Tuple)
    for known in functions
        known === f && return true
    end
    false
end

"""
Whether two operand lists hold the same values in the same places, so that a
pass which changed no operand can return the node it was given.
"""
function _brm_same_operands(a::Vector{Any}, b::Vector{Any})
    length(a) == length(b) || return false
    for i in eachindex(a)
        a[i] === b[i] || return false
    end
    true
end

"""
    _brm_map_operands(f, operands)

`map(f, operands)` for a tuple or a named tuple, which keeps its names. `f` is
compiled once, for an operand of any type.
"""
function _brm_map_operands(f::F, @nospecialize(operands::Tuple)) where {F}
    mapped = _brm_operands(operands)
    for i in eachindex(mapped)
        mapped[i] = f(mapped[i])
    end
    (mapped...,)
end
function _brm_map_operands(f::F, @nospecialize(operands::NamedTuple)) where {F}
    nfields(operands) == 0 && return operands
    NamedTuple{fieldnames(typeof(operands))}(_brm_map_operands(f, (operands...,)))
end
