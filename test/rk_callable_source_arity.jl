include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# One caller-owned operator with two Stan overloads of different argument
# counts. An RK graph entry takes exactly the arguments its nested call passes,
# so RK asks the callable-source provider once per argument count the program
# calls it with (`_rk_callable_source!(…, f, ::Val{N})`), and one BRMI calls both
# overloads under the operator's own name, each through its own entry.
module OverloadedCallable
using BayesianRegressionModels, StanBlocks, Distributions
import ReactiveKernels
import BayesianRegressionModels: _rk_callable_source!

# `lagged(x, first)`: x moved one row down, `first` in the first row;
# `lagged(x, first, scale)`: the same, scaled.
StanBlocks.@deffun begin
    lagged(x::vector[n], first::real)::vector[n] = begin
        y::vector[n]
        y[1] = first
        for i in 2:n
            y[i] = x[i - 1]
        end
        y
    end
    lagged(x::vector[n], first::real, scale::real)::vector[n] = scale * lagged(x, first)
end

function _rk_callable_source!(definitions, bindings, entry, ::typeof(lagged), ::Val{2})
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, first) = begin
        y = plate(eachindex(x)) do i
            i == 1 ? first : x[max(i - 1, 1)]
        end
        return y
    end))
    :done
end
function _rk_callable_source!(definitions, bindings, entry, ::typeof(lagged), ::Val{3})
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, first, scale) = begin
        y = plate(eachindex(x)) do i
            scale * (i == 1 ? first : x[max(i - 1, 1)])
        end
        return y
    end))
    :done
end

both(data) = @brm data begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 0.5)
    sigma ~ Exponential(1)
    m1 = lagged(x, a)
    m2 = lagged(x, a, exp(b))
    y1 .~ Normal.(m1, sigma)
    y2 .~ Normal.(m2, sigma)
end
one(data) = @brm data begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    m1 = lagged(x, a)
    y1 .~ Normal.(m1, sigma)
end

# A plain Julia function called with two argument counts and no provider.
shift(x, a) = x .+ a
shift(x, a, b) = x .+ a .+ b
plain(data) = @brm data begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    m1 = shift(x, a)
    m2 = shift(x, a, 0.5)
    y1 .~ Normal.(m1, sigma)
    y2 .~ Normal.(m2, sigma)
end

# An operator taking a function: `weigh(x) do i ... end` passes the `do` body.
StanBlocks.@deffun weigh(w, x::vector[n])::vector[n] = begin
    y::vector[n]
    for i in 1:n
        y[i] = w(i) * x[i]
    end
    y
end
function _rk_callable_source!(definitions, bindings, entry, ::typeof(weigh), ::Val{2})
    push!(definitions, :(ReactiveKernels.@kernel $entry(w, x) = begin
        y = plate(eachindex(x)) do i
            w(i) * x[i]
        end
        return y
    end))
    :done
end
twice(i) = 2.0 * i
weighed(data) = @brm data begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    m1 = weigh(x) do i
        twice(i) * a
    end
    y1 .~ Normal.(m1, sigma)
end

# An operator with an optional keyword: `scaled(x)` and `scaled(x; by)`. A
# nested RK graph call takes positional arguments only, so the keyword form's
# entry takes `by` as its last port.
StanBlocks.@deffun scaled(x::vector[n]; by::real = 1.0)::vector[n] = by * x
function _rk_callable_source!(definitions, bindings, entry, ::typeof(scaled), ::Val{1})
    push!(definitions, :(ReactiveKernels.@kernel $entry(x) = begin
        y = plate(eachindex(x)) do i
            x[i]
        end
        return y
    end))
    :done
end
function _rk_callable_source!(definitions, bindings, entry, ::typeof(scaled), ::Val{1}, ::Val{(:by,)})
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, by) = begin
        y = plate(eachindex(x)) do i
            by * x[i]
        end
        return y
    end))
    :done
end
keyworded(data) = @brm data begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    m1 = scaled(x)
    m2 = scaled(x; by = exp(a))
    y1 .~ Normal.(m1, sigma)
    y2 .~ Normal.(m2, sigma)
end

# Two keywords, written in either order: one signature, one entry, the values
# in the order of the sorted names (`by`, then `plus`).
affine(x; by, plus) = by .* x .+ plus
function _rk_callable_source!(definitions, bindings, entry, ::typeof(affine), ::Val{1}, ::Val{(:by, :plus)})
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, by, plus) = begin
        y = plate(eachindex(x)) do i
            by * x[i] + plus
        end
        return y
    end))
    :done
end
either_order(data) = @brm data begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    m1 = affine(x; by = exp(a), plus = 0.5)
    m2 = affine(x; plus = a, by = 2.0)
    y1 .~ Normal.(m1, sigma)
    y2 .~ Normal.(m2, sigma)
end
broadcast_keywords(data) = @brm data begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    m1 = affine.(x; by = 2.0, plus = a)
    y1 .~ Normal.(m1, sigma)
end

# A plain Julia function with a keyword and no provider stays one opaque
# binding, its call keeping the keyword.
bump(x; by) = x .+ by
bumped(data) = @brm data begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    m1 = bump(x; by = a)
    y1 .~ Normal.(m1, sigma)
end
end

const ARITY_DATA = (; x=[0.4, -0.2, 0.9, 0.3], y1=[0.5, 0.1, -0.4, 1.0], y2=[0.2, 0.6, -0.1, 0.8])
lagged_rows(x, first) = [first; x[1:end-1]]

@stestset "an overloaded operator is called with each argument count through its own entry" begin
    saved = deepcopy(ARITY_DATA)
    brmi = OverloadedCallable.both(ARITY_DATA)
    backend, problem = consumer_problem(brmi)
    names = coordinate_names(backend.model.layout)
    @test sort(names) == [:a, :b, :sigma]
    ia, ib, iσ = (findfirst(==(n), names) for n in (:a, :b, :sigma))
    oracle(u) = begin
        a, b, sigma = u[ia], u[ib], exp(u[iσ])
        m1 = lagged_rows(ARITY_DATA.x, a)
        logpdf(Normal(0, 1), a) + logpdf(Normal(0, 0.5), b) + logpdf(Exponential(1), sigma) + u[iσ] +
            sum(logpdf.(Normal.(m1, sigma), ARITY_DATA.y1)) +
            sum(logpdf.(Normal.(exp(b) .* m1, sigma), ARITY_DATA.y2))
    end
    stan = consumer_stan(brmi, "overloaded-callable"; mod=OverloadedCallable)
    for u in ([0.0, 0.0, 0.0], [0.3, -0.2, 0.1], [-0.4, 0.25, -0.3])
        check_consumer_point(problem, u, oracle)
        check_consumer_stan(problem, stan, [:a => "a", :b => "b", :sigma => "sigma"], backend, u)
    end
    emitted = BRM._rk_emit_ast(backend.plan)
    ports = Dict(BRM._rk_source_definition(d).name => length(BRM._rk_kernel_entry_ports(d))
        for d in emitted.defs if BRM._rk_source_definition(d).kind === :kernel)
    # the operator's own name for the first count, a fresh name for the next
    @test ports[:lagged] == 2
    @test ports[:lagged_3] == 3
    @test !any(p -> last(p) === OverloadedCallable.lagged, emitted.bindings)
    @test isequal(ARITY_DATA, saved)

    # one argument count: the entry keeps the operator's name
    backend, problem = consumer_problem(OverloadedCallable.one(ARITY_DATA))
    emitted = BRM._rk_emit_ast(backend.plan)
    kernels = [BRM._rk_source_definition(d).name for d in emitted.defs
        if BRM._rk_source_definition(d).kind === :kernel]
    @test :lagged in kernels && !(:lagged_3 in kernels)
end

@stestset "a function called with several argument counts and no provider keeps one binding" begin
    backend, problem = consumer_problem(OverloadedCallable.plain(ARITY_DATA))
    names = coordinate_names(backend.model.layout)
    ia, iσ = findfirst(==(:a), names), findfirst(==(:sigma), names)
    oracle(u) = begin
        a, sigma = u[ia], exp(u[iσ])
        logpdf(Normal(0, 1), a) + logpdf(Exponential(1), sigma) + u[iσ] +
            sum(logpdf.(Normal.(ARITY_DATA.x .+ a, sigma), ARITY_DATA.y1)) +
            sum(logpdf.(Normal.(ARITY_DATA.x .+ a .+ 0.5, sigma), ARITY_DATA.y2))
    end
    for u in ([0.0, 0.0], [0.3, -0.2])
        check_consumer_point(problem, u, oracle)
    end
    emitted = BRM._rk_emit_ast(backend.plan)
    @test count(p -> last(p) === OverloadedCallable.shift, emitted.bindings) == 1
end

@stestset "a `do` body passed to an operator stays a lambda whose calls are bound" begin
    body = BRM._BRMInlineBody(:((i,) -> twice(i) * w[i]), OverloadedCallable)
    bindings = Pair{Symbol,Any}[]
    lowered = BRM._rk_value_expr!(bindings, body, Set{Symbol}())
    @test Meta.isexpr(lowered, :->)
    @test lowered.args[1] == :((i,))
    @test any(p -> last(p) === OverloadedCallable.twice, bindings)
    # ReactiveKernelsPPL 0.1.392 binds the lambda's own parameter `i` (before,
    # `assignment references unknown name i`): the model is its hand-written
    # density. (`twice` is a plain Julia function, which Stan cannot call;
    # examples/EpiRenewal's `do`-form models check a `do` body against Stan.)
    data = (; x=ARITY_DATA.x, y1=ARITY_DATA.y1)
    brmi = OverloadedCallable.weighed(data)
    backend, problem = consumer_problem(brmi)
    names = coordinate_names(backend.model.layout)
    @test sort(names) == [:a, :sigma]
    ia, iσ = findfirst(==(:a), names), findfirst(==(:sigma), names)
    oracle(u) = begin
        a, sigma = u[ia], exp(u[iσ])
        m1 = [2.0 * i * a * x for (i, x) in enumerate(data.x)]
        logpdf(Normal(0, 1), a) + logpdf(Exponential(1), sigma) + u[iσ] +
            sum(logpdf.(Normal.(m1, sigma), data.y1))
    end
    for u in ([0.0, 0.0], [0.3, -0.2], [-0.4, 0.25])
        check_consumer_point(problem, u, oracle)
    end
end

kernel_ports(backend) = Dict(BRM._rk_source_definition(d).name => length(BRM._rk_kernel_entry_ports(d))
    for d in BRM._rk_emit_ast(backend.plan).defs if BRM._rk_source_definition(d).kind === :kernel)

@stestset "a call with keywords reaches its own entry, the keywords as its last ports" begin
    brmi = OverloadedCallable.keyworded(ARITY_DATA)
    backend, problem = consumer_problem(brmi)
    names = coordinate_names(backend.model.layout)
    @test sort(names) == [:a, :sigma]
    ia, iσ = findfirst(==(:a), names), findfirst(==(:sigma), names)
    oracle(u) = begin
        a, sigma = u[ia], exp(u[iσ])
        logpdf(Normal(0, 1), a) + logpdf(Exponential(1), sigma) + u[iσ] +
            sum(logpdf.(Normal.(ARITY_DATA.x, sigma), ARITY_DATA.y1)) +
            sum(logpdf.(Normal.(exp(a) .* ARITY_DATA.x, sigma), ARITY_DATA.y2))
    end
    stan = consumer_stan(brmi, "keyword-callable"; mod=OverloadedCallable)
    for u in ([0.0, 0.0], [0.3, -0.2], [-0.4, 0.25])
        check_consumer_point(problem, u, oracle)
        check_consumer_stan(problem, stan, [:a => "a", :sigma => "sigma"], backend, u)
    end
    ports = kernel_ports(backend)
    @test ports[:scaled] == 1
    @test ports[:scaled_1_by] == 2

    # either order of two keywords: one entry
    backend, problem = consumer_problem(OverloadedCallable.either_order(ARITY_DATA))
    names = coordinate_names(backend.model.layout)
    ia, iσ = findfirst(==(:a), names), findfirst(==(:sigma), names)
    oracle2(u) = begin
        a, sigma = u[ia], exp(u[iσ])
        logpdf(Normal(0, 1), a) + logpdf(Exponential(1), sigma) + u[iσ] +
            sum(logpdf.(Normal.(exp(a) .* ARITY_DATA.x .+ 0.5, sigma), ARITY_DATA.y1)) +
            sum(logpdf.(Normal.(2.0 .* ARITY_DATA.x .+ a, sigma), ARITY_DATA.y2))
    end
    for u in ([0.0, 0.0], [0.3, -0.2])
        check_consumer_point(problem, u, oracle2)
    end
    @test kernel_ports(backend)[:affine] == 3
    @test !any(name -> startswith(string(name), "affine_"), keys(kernel_ports(backend)))

    # a broadcast call has no positional spelling for its keywords
    @test_throws "broadcasts a call with keyword arguments" consumer_problem(
        OverloadedCallable.broadcast_keywords(ARITY_DATA))
end

@stestset "a keyword call without a keyword provider keeps its binding and keywords" begin
    backend, problem = consumer_problem(OverloadedCallable.bumped(ARITY_DATA))
    names = coordinate_names(backend.model.layout)
    ia, iσ = findfirst(==(:a), names), findfirst(==(:sigma), names)
    oracle(u) = begin
        a, sigma = u[ia], exp(u[iσ])
        logpdf(Normal(0, 1), a) + logpdf(Exponential(1), sigma) + u[iσ] +
            sum(logpdf.(Normal.(ARITY_DATA.x .+ a, sigma), ARITY_DATA.y1))
    end
    for u in ([0.0, 0.0], [0.3, -0.2])
        check_consumer_point(problem, u, oracle)
    end
    @test count(p -> last(p) === OverloadedCallable.bump, BRM._rk_emit_ast(backend.plan).bindings) == 1
end
