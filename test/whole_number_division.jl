# test/whole_number_division.jl — `1 / 8` of two whole numbers is 0.125 in a model, as in Julia.
#
# Stan divides two integers without the fraction. StanBlocks 0.2.171 makes `/` and `./`
# of two integers a real division. Every line below has Julia's density on SBBRMI, in
# each place where BRM writes a division: a likelihood, an assignment, an offset, a prior
# that reads a plate output, a scale, a cell and an argument of a component.
#
# Run: julia --startup-file=no --project=test test/whole_number_division.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

@brm function times(factor, b)
    out = b * factor
    return out
end
@brm function each_times(factors, b)
    out = b .* factors
    return out
end
@brm function times_half(count, b)
    out = b * (count / 2)
    return out
end

const NUMBERS = (; x=[1.0, 2.0, -0.5], n=3, k=2, m=4, c=[1, 2, 3], d=[2, 3, 4])
const Y = [0.3, -0.1, 0.2]
# A response's location, its value in Julia for the data and `b`, and statements before it.
line(location, julia, before...) = (; location, julia, before)
# One that reads the output `name` of a plate with these statements in its cell.
function cell_line(name, julia, cell, before...)
    plate = :(@plate for i in eachindex(x)
        $(before...)
        $name[i] = $cell
    end)
    line(:(1.0 .* $name), julia, plate)
end
const LINES = [
    line(:(b .* (1 / 8) .* x), (d, b) -> b .* (1 / 8) .* d.x),
    line(:(b .* (3 / 2) .* x), (d, b) -> b .* (3 / 2) .* d.x),
    line(:(exp.(b .* x) .^ (1 / 8)), (d, b) -> exp.(b .* d.x) .^ (1 / 8)),
    line(:(b .* (n / k) .* x), (d, b) -> b .* (d.n / d.k) .* d.x),
    line(:(b .* (1 / k) .* x), (d, b) -> b .* (1 / d.k) .* d.x),
    line(:(b .* (n ./ k) .* x), (d, b) -> b .* (d.n ./ d.k) .* d.x),
    line(:(b .* ((n .* k) / m) .* x), (d, b) -> b .* ((d.n .* d.k) / d.m) .* d.x),
    line(:(b .* ((n .* k) ./ m) .* x), (d, b) -> b .* ((d.n .* d.k) ./ d.m) .* d.x),
    line(:(b .* (c ./ d)), (d, b) -> b .* (d.c ./ d.d)),
    line(:(b .* (1 ./ d)), (d, b) -> b .* (1 ./ d.d)),
    line(:(b .* ((c .+ 1) ./ k)), (d, b) -> b .* ((d.c .+ 1) ./ d.k)),
    line(:(b .* div(n, k) .* x), (d, b) -> b .* div(d.n, d.k) .* d.x),
    line(:(s1 .* x), (d, b) -> b * (1 / 8) .* d.x, :(s1 = b * (1 / 8))),
    line(:(s2 .* x), (d, b) -> b * (d.n / d.k) .* d.x, :(s2 = b * (n / k))),
    line(:(s4 .* x), (d, b) -> b * (d.n / d.k) .* d.x, :(s3 = n / k), :(s4 = b * s3)),
    cell_line(:p1, (d, b) -> b * (1 / 8) .* d.x .+ d.n / d.k, :(b * (1 / 8) * x[i] + n / k)),
    cell_line(:p2, (d, b) -> b .* (d.c ./ d.d), :(b * (c[i] / d[i]))),
    # The quotient is an argument of a component, or the component divides its argument.
    line(:(c1 .* x), (d, b) -> b * (length(d.x) / 2) .* d.x, :(c1 ~ times(length(x) / 2, b))),
    line(:(c2 .* x), (d, b) -> b * (d.n / d.k) .* d.x, :(c2 ~ times(n / k, b))),
    line(:(c3 .* x), (d, b) -> b * (d.n / 2) .* d.x, :(c3 ~ times_half(n, b))),
    line(:(1.0 .* c4), (d, b) -> b .* (d.c ./ 2), :(c4 ~ each_times(c ./ 2, b))),
    cell_line(:p3, (d, b) -> b .* (d.c ./ 2) .+ d.x, :(w + x[i]), :(w ~ times(c[i] / 2, b))),
    cell_line(:p4, (d, b) -> b .* (d.c ./ d.d) .+ d.x, :(w + x[i]), :(w ~ times(c[i] / d[i], b))),
    cell_line(:p5, (d, b) -> b .* (1 ./ d.d) .+ d.x, :(w + x[i]), :(w ~ times(1 / d[i], b))),
    cell_line(:p6, (d, b) -> b .* (1.0 .+ d.c ./ 2) .+ d.x, :(w + x[i]), :(w ~ times(1.0 + c[i] / 2, b))),
    cell_line(:p7, (d, b) -> b * (length(d.x) / 2) .+ d.x, :(w + x[i]), :(w ~ times(length(x) / 2, b))),
    cell_line(:p8, (d, b) -> b .* (d.c ./ 2) .+ d.x, :(w + x[i]), :(w ~ times_half(c[i], b))),
]
response(j) = Symbol(:y_, j)
function model_of(lines)
    body = Any[:(b ~ Normal(0.0, 1.0))]
    for (j, l) in enumerate(lines)
        append!(body, l.before); push!(body, :($(response(j)) .~ Normal.($(l.location), 1.0)))
    end
    brm(Expr(:block, body...); mod=@__MODULE__)((; NUMBERS..., (response(j) => Y for j in eachindex(lines))...))
end
julia_density(lines, b) = logpdf(Normal(), b) + sum(l -> sum(logpdf.(Normal.(l.julia(NUMBERS, b), 1.0), Y)), lines)
function difference(lines)
    stan = build_stan(SBBRMI(model_of(lines); mod=@__MODULE__, total_groups=()), "whole_number_division_$(length(lines))")
    maximum(abs(BridgeStan.log_density(stan.model, [b]; propto=false) - julia_density(lines, b)) for b in (0.7, -0.4))
end
@stestset "a division of whole numbers keeps its fraction" begin
    # All lines in one model. Only when it differs, each one by itself.
    wrong = difference(LINES) < 1e-9 ? [] : [l.location for l in LINES if !(difference([l]) < 1e-9)]
    @test wrong == []
end

# Where the division stands in an offset, a prior that reads a plate output, or a scale:
# the same model with 0.125 written out.
eighth(x) = x
eighth(x::Expr) = x == :(1 / 8) ? 0.125 : Expr(x.head, map(eighth, x.args)...)
const PLACES = (
    offset=quote
        mu ~ 1 + offset((1 / 8) .* x)
        y .~ Normal.(mu, 1.0)
    end,
    prior=quote
        b ~ Normal(0.0, 1.0)
        @plate for i in eachindex(x)
            pred[i] = b * x[i]
        end
        s ~ Normal(sum(pred) * (1 / 8), 1.0)
        y .~ Normal.(s .* x, 1.0)
    end,
    scale=quote
        b ~ Normal(0.0, 1.0)
        y .~ Normal.(b .* x, 1 / 8)
    end)
function densities(body, name)
    model = brm(Base.remove_linenums!(deepcopy(body)); mod=@__MODULE__)((; NUMBERS..., y=Y))
    stan = build_stan(SBBRMI(model; mod=@__MODULE__, total_groups=()), name).model
    n = Int(BridgeStan.param_unc_num(stan))
    [BridgeStan.log_density(stan, u; propto=false) for u in (fill(0.7, n), [0.3 - 0.4j for j in 1:n])]
end
@stestset "a division of whole numbers in an offset, a prior and a scale" begin
    for (place, body) in pairs(PLACES)
        @test eighth(body) != body
        @test densities(body, "whole_number_$place") ≈ densities(eighth(body), "written_out_$place")
    end
end
