# Run: julia --startup-file=no --project=test test/description_products.jl
#
# A description writes `M .* B` of two arrays as `M ⊙ B`, the product of each
# entry, and every other product with a dot (decision 1odn9gj). `M .* B` and
# `M * B` of square matrices are two models, and both were written `M · B`. A
# product with a number is the same either way and keeps its dot.
using Test, BayesianRegressionModels, Distributions
using StanBlocks

# Independent toy data: no downstream case-study model or data.
const PRODUCT_DATA = (; x=[-1.0, 0.0, 1.0, 2.0], w=[0.5, 1.5, 2.5, 3.5],
    A=[0.1 0.2; 0.3 0.4], B=[1.0 2.0; 3.0 5.0], c=[2.0, 3.0], u=[0.2, 0.5],
    row_g=["a", "a", "b", "b"], g=["a", "b"], y=[0.2, 0.5, 0.8, 1.1])

describe(model; kwargs...) = brm_description(SBBRMI(model; mod=@__MODULE__); kwargs...)
has_equation(r, s) = any(e -> occursin(s, e), r.equations)
products(r) = filter(c -> c.kind === :call && get(c.keywords, :entrywise, false) === true,
    brm_description_components(r))
name(x) = "\\mathrm{$x}"
entrywise(a, b) = "\\left($(name(a)) \\odot $(name(b))\\right)"
dot(a, b) = "\\left($(name(a)) \\cdot $(name(b))\\right)"

@testset "a product of each entry and a matrix product differ" begin
    each = @brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        M = a .* A
        N = M .* B
        u .~ Normal.(N[:, 1], s)
    end
    whole = @brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        M = a .* A
        N = M * B
        u .~ Normal.(N[:, 1], s)
    end
    for texts in (description_texts(), description_texts(:de))
        e, w = describe(each; texts), describe(whole; texts)
        @test e.complete && w.complete
        @test has_equation(e, "\\mathrm{N}=" * entrywise(:M, :B))
        @test has_equation(w, "\\mathrm{N}=" * dot(:M, :B))
        # A number times an array has one reading.
        @test has_equation(e, "\\mathrm{M}=" * dot(:a, :A))
        @test has_equation(w, "\\mathrm{M}=" * dot(:a, :A))
        @test length(products(e)) == 1 && isempty(products(w))
        # The record is no keyword of the product.
        @test !occursin("entrywise", brm_description_markdown(e))
    end
end

@testset "the operands' shapes decide, wherever the model says them" begin
    r = describe(@brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        twice = 2 * a                 # a number the model computes
        total = sum(x)                # a number only its evaluation shows
        mu ~ 1 + x                    # one entry per row
        pair = x .* w
        scaled = twice .* x
        summed = total .* x
        fitted = mu .* w
        called = exp.(mu) .* w
        three = 2 .* x .* w
        plain = a * x
        y .~ Normal.(mu .* x .+ pair .+ scaled .+ summed .+ fitted .+ called .+ three .+ plain, s)
    end)
    @test r.complete
    @test has_equation(r, "\\mathrm{pair}=" * entrywise(:x, :w))
    @test has_equation(r, "\\mathrm{scaled}=" * dot(:twice, :x))
    @test has_equation(r, "\\mathrm{summed}=" * dot(:total, :x))
    @test has_equation(r, "\\mathrm{fitted}=" * entrywise(:mu, :w))
    @test has_equation(r, "\\mathrm{called}=\\left(\\exp\\left(\\mathrm{mu}\\right) \\odot \\mathrm{w}\\right)")
    @test has_equation(r, "\\mathrm{three}=\\left(\\left(2 \\cdot \\mathrm{x}\\right) \\odot \\mathrm{w}\\right)")
    @test has_equation(r, "\\mathrm{plain}=" * dot(:a, :x))
    @test has_equation(r, entrywise(:mu, :x))          # an argument of a law
end

@testset "a matrix scaled by a vector, row by row" begin
    each = describe(@brm PRODUCT_DATA begin
        s ~ Exponential(1)
        N = A .* c
        u .~ Normal.(N[:, 1], s)
    end)
    @test has_equation(each, "\\mathrm{N}=" * entrywise(:A, :c))
    whole = describe(@brm PRODUCT_DATA begin
        s ~ Exponential(1)
        v = A * c
        u .~ Normal.(v, s)
    end)
    @test has_equation(whole, "\\mathrm{v}=" * dot(:A, :c))
end

@testset "a plate's output is an array outside its cell" begin
    r = describe(@brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(x)
            z[i] = a * x[i]
        end
        v = z .* w
        y .~ Normal.(v, s)
    end)
    @test has_equation(r, "\\mathrm{v}=" * entrywise(:z, :w))
    @test length(products(r)) == 1
end

@testset "a cell's products" begin
    r = describe(@brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(u)
            M = a .* A
            N = M .* B
            P = M * B
            half = c[i] .* x
            each = x .* w
            u[i] ~ Normal(N[1, 1] + P[1, 2] + sum(half) + sum(each), s)
        end
    end)
    @test r.complete
    @test has_equation(r, dot(:a, :A))
    @test has_equation(r, entrywise("u\\_cell.M", :B))
    @test has_equation(r, dot("u\\_cell.M", :B))
    @test has_equation(r, "\\cdot \\mathrm{x}\\right)")
    @test has_equation(r, entrywise(:x, :w))
    @test length(products(r)) == 2
    @test !occursin("entrywise", brm_description_markdown(r))
end

@testset "a cell with a matrix function keeps each product's reading" begin
    # Such a cell is described by the body its backend emits.
    r = describe(@brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(u)
            M = exp(a .* A)
            N = M .* B
            u[i] ~ Normal(N[1, 1], s)
        end
    end)
    @test r.complete
    @test has_equation(r, dot(:a, :A))
    @test length(products(r)) == 1
end

# The prior of `name`, as its listing writes it.
function prior_math(r, name)
    law = only(p for p in r.priors if last(p.id) === name).distribution
    brm_description_math(law, law)
end
has_signs(text, each, whole) = count("\\odot", text) == each && count("\\cdot", text) == whole

@testset "the prior of a declared vector or matrix" begin
    r = describe(@brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        p[1:4] .~ Normal.(0, 1)
        b[1:4] .~ Normal.(p .* x, 1)
        d[1:4] .~ Normal.(a .* x, 1)
        P[1:2, 1:2] .~ Normal.(0, 1)
        T[1:2, 1:2] .~ Normal.(P .* A, 1)
        U[1:2, 1:2] .~ Normal.(P * A, 1)
        y .~ Normal.(b .+ d, s)
        u .~ Normal.(T[:, 1] .+ U[:, 1], s)
    end)
    @test r.complete
    @test occursin(entrywise(:p, :x), prior_math(r, :b))
    @test has_signs(prior_math(r, :d), 0, 1)           # a number times a vector
    @test occursin(entrywise(:P, :A), prior_math(r, :T))
    @test has_signs(prior_math(r, :U), 0, 1)           # the matrix product
end

@testset "the prior of a cell's own parameter" begin
    r = describe(@brm PRODUCT_DATA begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(u)
            number .~ Normal.(a .* x .* 2.0, 0.5)
            entry .~ Normal.(c[i] .* x, 0.5)           # one number per cell
            arrays .~ Normal.(x .* w, 0.5)
            called .~ Normal.(exp.(a) .* x, 0.5)
            both .~ Normal.(exp.(x) .* w, exp.(a .* x))
            u[i] ~ Normal(sum(number) + sum(entry) + sum(arrays) + sum(called) + sum(both), s)
        end
    end)
    @test r.complete
    @test has_signs(prior_math(r, :number), 0, 2)
    @test has_signs(prior_math(r, :entry), 0, 1)
    @test has_signs(prior_math(r, :arrays), 1, 0)
    @test has_signs(prior_math(r, :called), 0, 1)
    @test has_signs(prior_math(r, :both), 1, 1)
    # The statement and the listing of one law agree.
    statement(x) = only(e for e in r.equations if occursin("\\mathrm{$x}\\sim", e))
    @test has_signs(statement(:number), 0, 2)
    @test has_signs(statement(:entry), 0, 1)
    @test has_signs(statement(:arrays), 1, 0)
    @test has_signs(statement(:called), 0, 1)
    @test has_signs(statement(:both), 1, 1)
end

@testset "a sum over a plate's rows multiplies numbers" begin
    r = describe(@brm PRODUCT_DATA begin
        l ~ 1 + x
        s ~ Exponential(1)
        rows = groups(row_g => g)
        @plate for i in eachindex(u)
            u[i] ~ Normal(sum(exp.(l[rows[i]]) .* w[rows[i]]), s)
        end
    end)
    @test r.complete
    @test has_equation(r, "\\left(\\exp\\left({\\mathrm{l}}_{j}\\right) \\cdot {\\mathrm{w}}_{j}\\right)")
    @test !any(e -> occursin("\\odot", e), r.equations)
end

@testset "a hook for the product tells the two apart" begin
    hook = c -> get(c.keywords, :entrywise, false) ?
        BRMDescriptionFragment(prose=("Entry by entry.",), covers=(c.id,)) : nothing
    r = describe(@brm(PRODUCT_DATA, begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        v = x .* w
        y .~ Normal.(a .* v, s)
    end); hooks=((*) => hook,))
    @test r.complete
    @test count(==("Entry by entry."), r.prose) == 1
end
