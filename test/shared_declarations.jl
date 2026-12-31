# test/shared_declarations.jl — a model's cost grows with its statements, not
# with the paths through them.
#
# Run: julia --project=test test/shared_declarations.jl
#
# A column holds its whole definition, and all reads of a name share that one
# definition. The builder looked a column up in `IdSet`s and `IdDict`s, which
# compare and hash an immutable value by content, and several passes walked or
# rebuilt a definition again at each read of it. So the time to bind a model to
# data doubled with every statement that reads the one before it twice: 0.03 s
# at 12 such statements, 9.6 s at 20 (snag `builder-exponent-53370bcf`). Below,
# each chain has 2^n paths from its last statement to its first. Binding,
# replay, `deepcopy` and both backends' planning have to enter each definition
# once, and the passes that rebuild a model have to keep its definitions shared.
using Test
using BayesianRegressionModels
using Distributions
using ReactiveKernels, ReactiveKernelsPPL
using StanBlocks

const BRM = BayesianRegressionModels

const DATA = (; x=collect(1.0:5.0), y=collect(1.0:5.0), z=collect(1.0:3.0),
    v=[1.0, missing, 3.0, 4.0, 5.5], flag=[true, false, true, true, false], M=[i + 0.1j for i in 1:5, j in 1:3])

a(i) = Symbol(:a, i)
dotted_step(i) = :($(a(i)) = $(a(i - 1)) .+ 0.5 .* $(a(i - 1)))
chain(n, step=dotted_step) = Any[step(i) for i in 1:n]
model(statements...) = BRM.brm(Expr(:block, Iterators.flatten(statements)...); mod=@__MODULE__)
observed(location) = Any[:(sigma ~ Exponential(1)), :(y .~ Normal.($location, sigma))]
const COEFFICIENT = :(b ~ Normal(0, 1))
const PLATED = :(@plate for i in eachindex(x)
    a0[i] = b * x[i]
end)

BRM.@brm function shifted(x, flag, b)
    m = b .* x .+ flag
    return m
end

BRM.@brm function two_state(nc, nd, k)
    c = nc * exp(-k)
    d = nd + nc * (1 - exp(-k))
    return (; nc=c, nd=d)
end

# Each family reaches other passes of the builder and of the backends.
const FAMILIES = (
    # The report's chain, over data alone.
    data = n -> model([:(a0 = 1.0 .* x)], chain(n), observed(a(n))),
    # Undotted operators over a model value: each call is put to Julia.
    operators = n -> model([COEFFICIENT, :(a0 = b * x)],
        chain(n, i -> :($(a(i)) = $(a(i - 1)) + 0.5 * $(a(i - 1)))), observed(a(n))),
    # A name declared below its readers: the builder rebuilds every statement.
    forward = n -> model([:(a0 = b .* x)], chain(n), [COEFFICIENT], observed(a(n))),
    # A matrix product whose operand is the chain.
    matrix = n -> model([COEFFICIENT, :(a0 = b .* z)], chain(n), [:(m = M * $(a(n)))],
        observed(:m)),
    # A chain over a `@plate` output.
    plate = n -> model([COEFFICIENT, PLATED], chain(n), observed(a(n))),
    # A chain over a component that is given true/false values: SBBRMI asks each name
    # whether it holds some.
    flags = n -> model([COEFFICIENT, :(a0 ~ shifted(x, flag, b))], chain(n), observed(a(n))),
    # A resolved constant at the bottom: each backend substitutes it.
    constant = n -> model([COEFFICIENT, :(k = constant(sum(x))), :(a0 = (b * k) .* x)],
        chain(n), observed(a(n))),
    # Predictors over the chain: a data covariate, an offset of a model value.
    covariate = n -> model([:(a0 = 1.0 .* x)], chain(n), [:(mu ~ 1 + $(a(n)))], observed(:mu)),
    offset = n -> model([COEFFICIENT, :(a0 = b .* x)], chain(n),
        [:(mu ~ 1 + x + offset($(a(n))))], observed(:mu)),
)

# The definitions `brmi` holds, each counted once. One copied apart from its
# other reads counts again.
function definitions(brmi)
    seen = BRM._BRMVisitedDeclarations()
    enter(_) = nothing
    enter(x::BRM.NamedColumn) = (BRM._brm_first_visit!(seen, x) && enter(parent(x)); nothing)
    enter(x::BRM.ExprColumn) = BRM._brm_foreach_child(enter, x)
    foreach(enter, BRM._brm_operation_values(brmi))
    length(seen.entries)
end

bind(builder) = Base.invokelatest(builder, DATA)
# Whether `f`, once compiled, takes less than `limit` seconds.
function within(f, limit)
    took = minimum(@elapsed(Base.invokelatest(f)) for _ in 1:3)
    @test took < limit
    took < limit
end

@testset "$family: each definition is entered once" for (family, declare) in pairs(FAMILIES)
    @testset "the passes keep definitions shared" begin
        bound = bind(declare(12))
        expected = definitions(bound)
        # 12 steps and a few statements around them, where a tree has 2^12 leaves. Over
        # a component's result, each step adds three definitions instead of one.
        limit = family === :flags ? 60 : 30
        @test expected < limit
        @test definitions(BRM._brm_rebind_brmi(bound, DATA)) < limit
        @test definitions(deepcopy(bound)) == expected
        @test definitions(first(BRM._brm_resolve_constants(bound))) < limit
    end
    # 2^20 paths took every family above 0.5 s. 2^40 would not end, so the
    # longer chain runs only once the shorter one is fast.
    @testset "$n statements" for n in (20, 40)
        builder = declare(n)
        bound = bind(builder)
        within(() -> builder(DATA), 0.5) &&
            within(() -> BRM._brm_rebind_brmi(bound, DATA), 0.5) &&
            within(() -> deepcopy(bound), 0.5) &&
            within(() -> BRM._rk_emit_ast(BRM._brm_rk_plan(bound)), 0.5) &&
            within(() -> SBBRMI(bound; mod=@__MODULE__), 2) &&
            within(() -> BRM._brm_view_facts(bound), 0.5) || break
    end
end

@testset "a completed covariate is followed once per definition" begin
    declare(n) = model([:(mi(v) .~ Normal.(0, 1)), :(a0 = 1.0 .* v)], chain(n),
        [:(mu ~ 1 + zscale($(a(n))))], observed(:mu))
    for n in (20, 40)
        bound = bind(declare(n))
        within(() -> SBBRMI(bound; mod=@__MODULE__), 2) || break
    end
end

# Each component reads two returned fields of the one before.
@testset "a chain over returned fields calls each component once" begin
    step(i) = :($(a(i)) ~ two_state($(a(i - 1)).nc, $(a(i - 1)).nd, b))
    for n in (20, 40)
        bound = bind(model([COEFFICIENT, :(a0 ~ two_state(1.0, 0.5, b))], chain(n, step), observed(:($(a(n)).nc))))
        within(() -> SBBRMI(bound; mod=@__MODULE__), 10) &&
            within(() -> BRM._rk_emit_ast(BRM._brm_rk_plan(bound)), 10) || break
    end
end

@testset "the descriptor enters each definition once" begin
    builder = FAMILIES.offset(20)
    within(() -> brm_descriptor(builder, DATA), 5)
end

@testset "a chain has the value of its written-out expression" begin
    _, assignments = BRM._brm_resolve_data_assignments(bind(FAMILIES.data(3)); prefix="test")
    values = Dict(assignment.name => assignment.value for assignment in assignments)
    @test values[:a3] ≈ 1.5^3 .* DATA.x
end

# The table tells two names apart that hold one definition, as every unbound
# name does, and a definition apart from an equal one built elsewhere.
@testset "declarations are told apart by name and definition" begin
    table = BRM._BRMDeclarationTable{Int}()
    unbound(name) = BRM.NamedColumn(name, BRM.MissingColumn())
    table[unbound(:p)] = 1
    table[unbound(:q)] = 2
    @test map(name -> get(table, unbound(name), 0), (:p, :q, :r)) == (1, 2, 0)
    declared() = BRM.NamedColumn(:p, BRM.ExprColumn(+, 1.0, 2.0))
    one, other = declared(), declared()
    @test one === other
    table[one] = 3
    @test get(table, one, 0) == 3
    @test get(table, other, 0) == 0
    @test get!(() -> 4, table, other) == 4
    @test get!(() -> 5, table, other) == 4
end
