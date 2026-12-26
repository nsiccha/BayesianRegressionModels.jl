# julia --project=test test/rk_same_world.jl
#
# Construct and call inside one function. A top-level call after construction,
# or a call through the query wrapper, can already see newly defined methods.
#
# "shadows a helper name", "depend on its caller" and "law edit" compile no model.
using Test, BayesianRegressionModels, Distributions, Statistics
using CategoricalArrays: categorical
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
# `entry_data` and `entry_kernel` split the data off with the C++ back end, also when the
# kernel runs in Julia.
using ReactiveKernelsCpp
using DifferentiationInterface: AutoEnzyme
import Enzyme
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels
const RK = ReactiveKernels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
const REVERSE = AutoEnzyme(; mode=Enzyme.Reverse)

module FirstProvider
function affine end
end
module SecondProvider
function affine end
end

# These providers emit identical source. The only difference is the value
# captured under the same name in each program.
function BRM._rk_callable_source!(definitions, bindings, entry,
        f::Union{typeof(FirstProvider.affine),typeof(SecondProvider.affine)})
    offset = Symbol(entry, :_offset)
    shifted = Symbol(entry, :_shifted)
    push!(bindings, offset => (f === FirstProvider.affine ? 0.25 : -0.75))
    # Ordinary helpers may refer to a function later in the source.
    push!(definitions, :(function $entry(x, a)
        return $shifted(x .* a)
    end))
    push!(definitions, :(function $shifted(x)
        return x .+ $offset
    end))
    :done
end

center_rows(x, k) = x .- k
function centered(f)
    brm(quote
        k = constant(mean(x))
        z = center_rows(x, k)
        a ~ Normal(0, 1)
        mu = $f(z, a)
        y .~ Normal.(mu, 1)
    end; mod=@__MODULE__)
end

# Only the helper calls the child. Editing the child affects the next build.
const SHIFT_GRAPH = RK.KernelSpec(:(shift_graph(x) = begin
    shifted = x .+ 0.25
    return shifted
end); mod=@__MODULE__)
function via_child end
function BRM._rk_callable_source!(definitions, bindings, entry, ::typeof(via_child))
    child = Symbol(entry, :_child)
    push!(bindings, child => SHIFT_GRAPH)
    push!(definitions, :(function $entry(x, a)
        return $child(x .* a)
    end))
    :done
end

# A provider graph calls a second graph through a named endpoint.
function accumulated end
function BRM._rk_callable_source!(definitions, bindings, entry, ::typeof(accumulated))
    child = Symbol(entry, :_child)
    push!(definitions, :(ReactiveKernels.@kernel $child(x, gain) = begin
        values = ReactiveKernels.scan(x; init=0.0) do carry, value
            next = carry + gain * value
            (next, next)
        end
        locations() = values
    end))
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, gain) = begin
        values = $child(x, gain).locations()
        return values
    end))
    :done
end

function direct_sampler(rk, u)
    plan = rk_bound_plan(rk)
    data = entry_data(plan)
    kernel = RK.prepare(entry_kernel(rk.model, plan; want=:sampler))
    value = kernel(u, data)
    ad = RK.prepare_ad(kernel, REVERSE, u, data; active=:unconstrained)
    result, gradient = RK.ad_value_and_gradient(ad, u, data)
    @test result ≈ value
    @test value ≈ prepare_query(rk.model, plan, :sampler)(u)
    (; kernel, data, value, gradient)
end

function check_linear(rk, x, y, offset; gradient=true)
    a = 0.3
    bound = rk_bound_data(rk)
    query = RK.prepare(rk.model.spec; have=(:unconstrained, keys(bound)...),
        want=:mu, bound, type_stability=:error, type_stability_level=:all)
    mu = x .* a .+ offset
    @test query([a]) ≈ mu
    density = logpdf(Normal(), a) + sum(logpdf.(Normal(), y .- mu))
    if gradient
        result = direct_sampler(rk, [a])
        @test result.value ≈ density
        @test result.gradient ≈ [sum(x .* (y .- mu)) - a]
    else
        @test prepare_query(rk.model, rk_bound_plan(rk), :sampler)([a]) ≈ density
    end
    query
end

function check_capture(rk)
    # Isolate BRM's own construction and capture from the graph executor
    # and any compiler work done by the AD backend.
    emitted = BRM._rk_retained_program(rk)
    world = Base.get_world_counter()
    program = EXT._RKProgram(emitted)
    source = EXT._rk_captured_model(program)
    target = EXT._rk_target_model(program)
    @test Base.get_world_counter() == world
    @test (source === target) == isempty(emitted.laws)
end

function check_providers(data)
    x = data.x .- mean(data.x)
    builder = centered(FirstProvider.affine)
    first = RKBRMI(builder(data))
    @test !haskey(rk_bound_data(first), :k)
    original = check_linear(first, x, data.y, 0.25)
    check_capture(first)
    second = RKBRMI(centered(SecondProvider.affine)(data))
    @test BRM._rk_retained_program(first).defs == BRM._rk_retained_program(second).defs
    check_linear(second, x, data.y, -0.75)
    @test original([-0.5]) ≈ -0.5 .* x .+ 0.25

    design = (; x=[4., 7.], y=[0.6, -0.3])
    state = brm_fitted_state(first)
    for reopened in (reprocess(first, design), RKBRMI(builder(design), state))
        bound = rk_bound_data(reopened)
        query = RK.prepare(reopened.model.spec; have=(:unconstrained, keys(bound)...),
            want=:mu, bound)
        @test query([0.3]) ≈ (design.x .- mean(data.x)) .* 0.3 .+ 0.25
    end
end

function check_bound_child(data)
    model = centered(via_child)(data)
    x = data.x .- mean(data.x)
    before = RKBRMI(model)
    original = SHIFT_GRAPH.ports[:shifted]
    try
        SHIFT_GRAPH.ports[:shifted] = SHIFT_GRAPH.ports[:x]
        # Prepare the query only after the edit, to isolate what the
        # emitted helper retained at model construction. The values show which
        # child a model holds; the other sets check gradients.
        check_linear(before, x, data.y, 0.25; gradient=false)
        check_linear(RKBRMI(model), x, data.y, 0.0; gradient=false)
    finally
        SHIFT_GRAPH.ports[:shifted] = original
    end
end

function check_nested(data)
    model = @brm data begin
        a ~ Normal(0, 1)
        mu = accumulated(x, a)
        y .~ Normal.(mu, 1)
    end
    rk = RKBRMI(model)
    check_linear(rk, cumsum(data.x), data.y, 0.0)
    check_capture(rk)
end

function check_overlay(data)
    model = @brm data begin
        mu ~ 1 + x + (1 | g)
        sd(mu, g) ~ Exponential(1)
        y .~ Normal.(mu, 1)
    end
    rk = RKBRMI(model)
    authored = rkppl_model(rk)
    @test !isempty(BRM._rk_retained_program(rk).laws)
    @test BRM._rk_target_model(rk) !== authored
    @test rkppl_model(rk) === authored
    check_capture(rk)
    u = collect(range(-0.2, 0.3; length=rk.model.layout.total))
    result = direct_sampler(rk, u)
    h = 1e-5
    fd = map(eachindex(u)) do j
        plus, minus = copy(u), copy(u)
        plus[j] += h
        minus[j] -= h
        (result.kernel(plus, result.data) - result.kernel(minus, result.data)) / (2h)
    end
    @test result.gradient ≈ fd atol=2e-5 rtol=2e-5

    # A data-free replay with the same labels supplied as strings needs
    # new typed ports. It can still share definitions and scoped edits.
    opened = RKBRMI(model, brm_fitted_state(rk))
    design = merge(data, (; g=String.(data.g)))
    replay = reprocess(opened, design; resample_groups=(:g,))
    @test replay.model !== opened.model
    @test rkppl_model(replay) === rkppl_model(opened)
    @test BRM._rk_target_model(replay) === BRM._rk_target_model(opened)
    @test coordinate_names(replay.model.layout) == coordinate_names(rk.model.layout)
    other = direct_sampler(replay, u)
    @test other.value ≈ result.value
    @test other.gradient ≈ result.gradient
end

const DATA = (; x=[-1.0, 0.2, 0.6, 1.4], y=[0.1, -0.4, 0.3, 0.8])

@stestset "helper, fit constant and independent scopes" begin
    check_providers(DATA)
end

@stestset "a formal argument shadows a helper name" begin
    defs = [:(function twice(shifted); 2 * shifted; end),
        :(function shifted(x); twice(x) + offset; end)]
    for source in (defs, reverse(defs))
        program = BRM._RKEmittedProgram(deepcopy(source), Expr(:block), [:offset => 0.25])
        local_values = EXT._rk_definitions(program)
        @test local_values.shifted(3.0) == 6.25
        @test program.defs == source
    end
    # The local keyword shadows the second helper, but its default
    # still needs the provider's offset.
    keywords = [:(function add(x; shifted=offset); x + shifted; end),
        :(function shifted(x); add(x) + add(x; shifted=x); end)]
    program = BRM._RKEmittedProgram(keywords, Expr(:block), [:offset => 0.25])
    @test EXT._rk_definitions(program).shifted(3.0) == 9.25
end

@stestset "local names and labels do not make a helper depend on its caller" begin
    caller = :(function twice(x); 2 * shifted(x); end)
    leaf = :(function add(x; twice=1); x + twice; end)
    # A spurious edge from shifted to twice used to leave shifted
    # undefined in twice when the source listed shifted first.
    helpers = [
        :(function shifted(x); twice = x + 1; twice; end),
        :(function shifted(x); twice, z = (x, 1); twice + z; end),
        :(function shifted(x); add(x; twice=1); end),
        :(function shifted(x; z=(twice=1,).twice); x + z; end),
        :(function shifted(x); (twice=x+1,).twice; end),
        :(function shifted(x); (; twice=x+1).twice; end),
        :(function shifted(x); let twice = x + 1; twice; end; end),
        :(function shifted(x); z = 1; for twice in [x]; z += twice; end; z; end),
        :(function shifted(x); sum(map(twice -> twice + 1, [x])); end),
        :(function shifted(x); sum(map([x]) do y; twice = y + 1; twice; end); end),
        :(function shifted(x); sum(twice + 1 for twice in [x] if twice > 0); end),
        # A local binding must not hide a genuine read outside its scope.
        :(function shifted(x); let add = add(x); add; end; end),
        :(function shifted(x); sum(map(add, [x])) + sum(add -> add, [0]); end),
        :(function shifted(x); sum(add.([x])); end)]
    for helper in helpers, source in ([helper, caller, leaf], [caller, helper, leaf])
        program = BRM._RKEmittedProgram(deepcopy(source), Expr(:block))
        @test EXT._rk_definitions(program).twice(3.0) == 8.0
        @test program.defs == source
    end
end

@stestset "a law edit introduces a helper" begin
    definitions = [:(law(x) = begin y ~ Normal(x, 1) end),
        :(function adjust(x); x / 2; end), :(function other(x); 2 * x; end)]
    program = BRM._RKEmittedProgram(definitions, Expr(:block))
    edit(f, scale) = BRM._RKLawOverlay(Any[:(y = $f(x) * $scale)])
    program.laws[:law] = edit(:adjust, 1.0)
    reads = BRM._rk_law_reads(program)
    used = only(d.used for d in BRM._rk_definition_order(program) if d.name === :law)
    @test :adjust in used
    @test :other ∉ used && :x ∉ used
    positions = Dict(:other => 1, :adjust => 2, :Normal => 3)
    @test BRM._rk_read_indices(positions, used) == [2, 3]
    program.laws[:law] = edit(:adjust, 3.0)
    @test BRM._rk_law_reads(program) == reads
    program.laws[:law] = edit(:other, 1.0)
    @test BRM._rk_law_reads(program) != reads
end

@stestset "a helper retains the child kernel it was built with" begin
    check_bound_child(DATA)
end

@stestset "nested provider kernels" begin
    check_nested(DATA)
end

@stestset "submodel with a law overlay" begin
    check_overlay((; DATA..., g=categorical(["a", "b", "a", "b"])))
end
