# A comprehension or generator in a model-scope value expression is Julia over
# model values, as an `@plate` cell body is (snag rkbrmi-model-sco-2bb86401).
# RKBRMI evaluates it in the model's program and differentiates it; SBBRMI
# refuses it by name, because Stan's model scope has no comprehension.
using Test, Distributions, BayesianRegressionModels, StanBlocks
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme

# The lower-triangular factor of the report as a caller-defined function: the
# route that already worked, and the comprehension's reference value.
function tri_factor(d::AbstractVector, o::AbstractVector)
    k = length(d)
    A = zeros(promote_type(eltype(d), eltype(o)), k, k)
    m = 0
    for i in 1:k
        A[i, i] = d[i]
        for j in 1:(i - 1)
            m += 1
            A[i, j] = o[m]
        end
    end
    A
end

const tri_data = (; n3=3, nl=3, pos=[0 0 0; 1 0 0; 2 3 0], y=[0.5, 1.0, 2.0])

# The report's model: a diagonal and the strictly lower entries, each its own
# declared vector, filled into a 3 x 3 model-valued matrix.
const comprehension_model = @brm begin
    dg[1:n3] .~ Normal.(0.0, 1.0)
    lo[1:nl] .~ Normal.(0.0, 1.0)
    A = [i == j ? exp(dg[i]) : i > j ? lo[pos[i, j]] : 0.0 for i in 1:n3, j in 1:n3]
    y .~ Normal.(vec(sum(A; dims=2)), 1.0)
end
const function_model = @brm begin
    dg[1:n3] .~ Normal.(0.0, 1.0)
    lo[1:nl] .~ Normal.(0.0, 1.0)
    A = tri_factor(exp.(dg), lo)
    y .~ Normal.(vec(sum(A; dims=2)), 1.0)
end

tri_value(dg, lo, data) = [i == j ? exp(dg[i]) : i > j ? lo[data.pos[i, j]] : 0.0
    for i in 1:data.n3, j in 1:data.n3]
tri_oracle(values, data) = sum(logpdf.(Normal(), values.dg)) +
    sum(logpdf.(Normal(), values.lo)) +
    sum(logpdf.(Normal.(vec(sum(tri_value(values.dg, values.lo, data); dims=2)), 1.0), data.y))

# The unconstrained coordinates of `names` (each unbounded here), grouped by the
# declaration they belong to, e.g. `dg.2` into `dg`.
function declared_values(names, u)
    groups = Dict{Symbol,Vector{Float64}}()
    for (name, value) in zip(names, u)
        key = Symbol(first(split(string(name), '.')))
        push!(get!(groups, key, Float64[]), value)
    end
    (; (key => value for (key, value) in groups)...)
end

function fd_gradient(f, u; h=1e-6)
    map(eachindex(u)) do j
        plus, minus = copy(u), copy(u)
        plus[j] += h
        minus[j] -= h
        (f(plus) - f(minus)) / (2h)
    end
end

# The RK density and its native Enzyme reverse gradient against an oracle over
# the declared values, at several points.
function check_rk(brmi, oracle; points=3)
    backend = RKBRMI(brmi)
    problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    names = coordinate_names(backend.model.layout)
    n = LogDensityProblems.dimension(problem)
    @test length(names) == n
    reference(u) = oracle(declared_values(names, u))
    for k in 1:points
        u = 0.4 .* sin.(1.3 .* k .* (1:n))
        @test LogDensityProblems.logdensity(problem, u) ≈ reference(u) atol=1e-10
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test value ≈ reference(u) atol=1e-10
        @test gradient ≈ fd_gradient(reference, u) atol=1e-5 rtol=1e-5
    end
    backend, problem
end

@testset "a model-scope comprehension over sampled values is Julia on RKBRMI" begin
    for builder in (comprehension_model, brm(comprehension_model.source; mod=@__MODULE__))
        brmi = builder(tri_data)
        # The iteration names are the comprehension's own: no model value or
        # data read is named `i` or `j`.
        @test !any(key -> key in (:i, :j), keys(getfield(brmi, :operations)))
        backend, problem = check_rk(brmi, values -> tri_oracle(values, tri_data))
        # The same model through the caller-defined function.
        reference = rk_logdensity_problem(RKBRMI(function_model(tri_data));
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        u = [0.3, -0.2, 0.1, 0.25, -0.15, 0.05]
        @test LogDensityProblems.logdensity(problem, u) ≈
            LogDensityProblems.logdensity(reference, u) atol=1e-12
        # It prints as written.
        @test occursin("for i = 1:n3, j = 1:n3]", sprint(show, brmi))
    end
end

@testset "generators, typed comprehensions and likelihood arguments" begin
    data = (; n3=3, w=[0.5, 1.5, 2.0], y=[0.5, 1.0, 2.0])
    generated = @brm data begin
        dg[1:n3] .~ Normal.(0.0, 1.0)
        s = sum(exp(dg[k]) for k in 1:n3)
        v = Float64[w[k] * dg[k] + s for k in 1:n3]
        y .~ Normal.([v[i] - dg[i] / 2 for i in 1:n3], 1.0)
    end
    function generated_oracle(values)
        dg = values.dg
        s = sum(exp, dg)
        v = data.w .* dg .+ s
        sum(logpdf.(Normal(), dg)) + sum(logpdf.(Normal.(v .- dg ./ 2, 1.0), data.y))
    end
    check_rk(generated, generated_oracle)
end

# A caller-defined function that consumes a generator.
sum_of(values) = sum(values)

@testset "a generator to a caller-defined function, a filter and a module constant" begin
    data = (; n3=3, y=[0.5, 1.0, 2.0])
    consumed = @brm data begin
        dg[1:n3] .~ Normal.(0.0, 1.0)
        s = sum_of(exp(dg[k]) for k in 1:n3)
        t = sum([dg[i] for i in 1:n3 if i > 1])
        y .~ Normal.([pi * dg[i] + s - t for i in 1:n3], 1.0)
    end
    function consumed_oracle(values)
        dg = values.dg
        mean = pi .* dg .+ sum(exp, dg) .- sum(dg[2:3])
        sum(logpdf.(Normal(), dg)) + sum(logpdf.(Normal.(mean, 1.0), data.y))
    end
    check_rk(consumed, consumed_oracle)
end

@testset "a nested `for` comprehension" begin
    # Two `for` clauses collect a flattened generator (Enzyme snag reverse-through-f22f5200).
    Enzyme.require_dogfood_repairs(:reverse_phi_anything_bytes;
        requester="test/model_comprehensions.jl (nested `for` gradient)")
    data = (; n3=3, y=[0.5, 1.0, 2.0])
    nested = @brm data begin
        dg[1:n3] .~ Normal.(0.0, 1.0)
        s = sum([dg[i] * dg[j] for i in 1:n3 for j in 1:i])
        y .~ Normal.(s, 1.0)
    end
    nested_oracle(dg) = sum(logpdf.(Normal(), dg)) +
        sum(logpdf.(Normal(sum(dg[i] * dg[j] for i in 1:3 for j in 1:i), 1.0), data.y))
    problem = rk_logdensity_problem(RKBRMI(nested);
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    u = [0.1, -0.2, 0.3]
    @test LogDensityProblems.logdensity(problem, u) ≈ nested_oracle(u) atol=1e-10
    @test LogDensityProblems.logdensity_and_gradient(problem, u)[2] ≈
        fd_gradient(nested_oracle, u) atol=1e-5 rtol=1e-5
end

@testset "an iteration name hides a data column and a model value of that name" begin
    data = (; n3=3, i=[10.0, 20.0, 30.0], y=[0.5, 1.0, 2.0])
    shadowed = @brm data begin
        dg[1:n3] .~ Normal.(0.0, 1.0)
        k ~ Normal(0.0, 1.0)
        v = [dg[i] * i + sum(k for k in 1:i) for i in 1:n3]
        y .~ Normal.(v .+ k, 1.0)
    end
    function shadowed_oracle(values)
        dg, k = values.dg, only(values.k)
        v = [dg[i] * i + sum(1:i) for i in 1:3]
        sum(logpdf.(Normal(), dg)) + logpdf(Normal(), k) +
            sum(logpdf.(Normal.(v .+ k, 1.0), data.y))
    end
    check_rk(shadowed, shadowed_oracle)
end

@testset "a data matrix contracts with a comprehension's value" begin
    # The length probe evaluates the comprehension, so `X * v` is the matrix
    # product of a 2 x 3 design with a vector of 3.
    data = (; n3=3, X=[1.0 0.0 2.0; 0.0 1.0 1.0], y=[0.5, 1.0])
    product = @brm data begin
        dg[1:n3] .~ Normal.(0.0, 1.0)
        v = [exp(dg[i]) for i in 1:n3]
        y .~ Normal.(X * v, 1.0)
    end
    product_oracle(values) = sum(logpdf.(Normal(), values.dg)) +
        sum(logpdf.(Normal.(data.X * exp.(values.dg), 1.0), data.y))
    check_rk(product, product_oracle)
end

# The program RKBRMI hands ReactiveKernelsPPL holds each comprehension and
# generator as the author wrote it (snag rkbrmi-rewrites-41766801), so RKPPL and
# ReactiveKernels lower it as they lower a hand-written `@rkppl` model.
@testset "the emitted program keeps comprehensions and generators as written" begin
    data = (; n3=3, w=[0.5, 1.5, 2.0], y=[0.5, 1.0, 2.0])
    model = @brm data begin
        dg[1:n3] .~ Normal.(0.0, 1.0)
        s = sum(exp(dg[k]) for k in 1:n3)
        v = Float64[w[k] * dg[k] + s for k in 1:n3]
        y .~ Normal.([v[i] - dg[i] / 2 for i in 1:n3], 1.0)
    end
    source = rkppl_source(RKBRMI(model); part=:main)
    @test occursin(r"sum\(\(exp\(\w+\[k\]\) for k = 1:\w+\)\)", source)
    @test occursin("Float64[", source)
    @test occursin(r"for i = 1:\w+\]", source)
    @test !occursin("Base.collect", source)
    @test !occursin("Base.sum", source)
end

@testset "a generator in an @plate cell stays in the cell" begin
    # It reaches the cell as written, not as a separate `brm_generator` kernel.
    cell = (; v=[1.0, 2.0, 4.0], y=[0.1, 0.5, 1.0])
    plate = @brm cell begin
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            y[i] ~ Normal(v[i] + a + sum(t for k in 1:1, t in v), 1.0)
        end
    end
    rk = RKBRMI(plate)
    full = rkppl_source(rk)
    @test occursin(r"sum\(\(t for k = 1:1, t = \w+\)\)", full)
    @test !occursin("brm_generator", full)
    @test !occursin("Base.collect", full)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for a in (0.3, -0.7)
        expected = logpdf(Normal(), a) +
            sum(logpdf.(Normal.(cell.v .+ a .+ sum(cell.v), 1.0), cell.y))
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, [a])
        @test value ≈ expected atol=1e-10
        @test gradient ≈ fd_gradient(u -> logpdf(Normal(), u[1]) +
            sum(logpdf.(Normal.(cell.v .+ u[1] .+ sum(cell.v), 1.0), cell.y)), [a]) atol=1e-6
    end
end

@testset "SBBRMI refuses a model-scope comprehension by name" begin
    error = try
        SBBRMI(comprehension_model(tri_data); mod=@__MODULE__)
        nothing
    catch err
        err
    end
    @test error isa ErrorException
    message = sprint(showerror, error)
    @test occursin("SBBRMI: the model-scope comprehension", message)
    @test occursin("lo[pos[i, j]]", message)
    @test occursin("@deffun", message)
end
